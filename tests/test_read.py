"""Tests for czi2tif.read: calibration, CZI scenes/dimensions, LIF frames."""

import xml.etree.ElementTree as ET
from collections import namedtuple
from unittest.mock import patch

import numpy as np
import pytest
from tifffile import TiffFile

from czi2tif.export import Calibration, ExportParams
from czi2tif.read import (
    czi_channel_names,
    czi_frame_interval_s,
    get_calibration,
    lif_calibration,
    lif_frame_interval_s,
    process_czi,
    process_file,
    process_lif,
    read_czi_mosaic_scene,
    read_czi_scene,
)

Y, X = 4, 6  # Unequal spatial lengths so transposes cannot pass accidentally.


def _plane(base, h=Y, w=X):
    return (base + np.arange(h * w, dtype=np.uint16).reshape(h, w)).astype(np.uint16)


# ---------------------------------------------------------------------------
# CZI fakes
# ---------------------------------------------------------------------------


class FakeBBox:
    def __init__(self, x, y, w, h):
        self.x, self.y, self.w, self.h = x, y, w, h


class FakeCzi:
    """Deterministic stand-in for aicspylibczi.CziFile.

    planes maps (scene, t, z, c) coordinates to 2D arrays. Omitted T/Z/C
    constraints read the whole range, matching aicspylibczi's multi-plane
    read_image; multi-plane reads of mixed dtypes fail like inconsistent
    PixelTypes. Mosaic planes maps (scene, t, z, c) to 2D arrays; every
    read_mosaic call is recorded.
    """

    _COORD_INDEX = {"S": 0, "T": 1, "Z": 2, "C": 3}

    def __init__(
        self,
        dims,
        shape,
        planes=None,
        mosaic=None,
        bboxes=None,
        whole_bbox=None,
        meta=None,
        is_mosaic_flag=None,
        read_dim_order=None,
        batch_reads=True,
    ):
        self._dims = dims
        self._shape = shape
        self._planes = planes or {}
        self._mosaic = mosaic or {}
        self._bboxes = bboxes
        self._whole_bbox = whole_bbox
        self.meta = meta if meta is not None else ET.fromstring("<root/>")
        self.mosaic_calls = []
        self.read_image_calls = []
        self._read_dim_order = read_dim_order
        self._batch_reads = batch_reads
        if is_mosaic_flag is not None:
            self.is_mosaic = lambda: is_mosaic_flag

    @property
    def dims(self):
        return self._dims

    def get_dims_shape(self):
        return self._shape

    def read_image(self, **kwargs):
        self.read_image_calls.append(dict(kwargs))
        constraints = {dim: value for dim, value in kwargs.items() if dim in self._COORD_INDEX}
        keys = [
            key
            for key in self._planes
            if all(key[self._COORD_INDEX[dim]] == value for dim, value in constraints.items())
        ]
        if not keys:
            raise KeyError(f"No matching planes for {kwargs!r}")
        if len(keys) > 1 and not self._batch_reads:
            raise RuntimeError("FakeCzi multi-plane read disabled")
        dtypes = {np.asarray(self._planes[key]).dtype for key in keys}
        if len(dtypes) > 1:
            raise RuntimeError("Selected subblocks have inconsistent PixelTypes.")

        if self._read_dim_order is not None:
            labels = list(self._read_dim_order)
        else:
            labels = [dim for dim in ("S", "T", "C", "Z") if dim in self._dims]
            labels += ["Y", "X"]

        first = np.asarray(self._planes[keys[0]])
        coordinate_values = {}
        shape = []
        for label in labels:
            if label in self._COORD_INDEX:
                index = self._COORD_INDEX[label]
                values = sorted({key[index] for key in keys})
                coordinate_values[label] = values
                shape.append(len(values))
            elif label == "Y":
                shape.append(first.shape[0])
            elif label == "X":
                shape.append(first.shape[1])
            else:
                raise ValueError(f"Unsupported fake dimension label {label!r}")

        array = np.empty(tuple(shape), dtype=first.dtype)
        spatial_order = [label for label in labels if label in ("Y", "X")]
        for key in keys:
            plane = np.asarray(self._planes[key])
            if plane.shape != first.shape:
                raise ValueError("Inconsistent plane shape in fake CZI.")
            if spatial_order == ["X", "Y"]:
                value = plane.T
            else:
                value = plane
            index = []
            for label in labels:
                if label in self._COORD_INDEX:
                    axis = self._COORD_INDEX[label]
                    index.append(coordinate_values[label].index(key[axis]))
                else:
                    index.append(slice(None))
            array[tuple(index)] = value
        return array, list(zip(labels, shape))

    def read_mosaic(self, region=None, scale_factor=1, **kwargs):
        self.mosaic_calls.append({"region": region, **kwargs})
        key = (kwargs.get("S", 0), kwargs.get("T", 0), kwargs.get("Z", 0), kwargs.get("C", 0))
        return self._mosaic[key][np.newaxis, :, :]

    def get_all_mosaic_scene_bounding_boxes(self):
        return self._bboxes

    def get_mosaic_bounding_box(self):
        return self._whole_bbox


def _distance_element(axis, value, ns=None):
    q = f"{{{ns}}}Distance" if ns else "Distance"
    v = f"{{{ns}}}Value" if ns else "Value"
    e = ET.Element(q, {"Id": axis})
    c = ET.SubElement(e, v)
    c.text = value
    return e


def _czi_xml(x=None, y=None, z=None, ns=None):
    root = ET.Element("root")
    if x is not None:
        root.append(_distance_element("X", x, ns=ns))
    if y is not None:
        root.append(_distance_element("Y", y, ns=ns))
    if z is not None:
        root.append(_distance_element("Z", z, ns=ns))
    return root


def _czi_channels_xml(channels):
    entries = "".join(
        f'<Channel Id="Channel:{index}" Name="{name}"/>' for index, name in enumerate(channels)
    )
    return f"<Channels>{entries}</Channels>"


def _czi_document_xml(
    *,
    t_inner="",
    channels=None,
    display_channels=None,
    timespan=None,
    extra="",
    namespace=None,
):
    root_open = f'<ImageDocument xmlns="{namespace}">' if namespace else "<ImageDocument>"
    parts = [root_open, "<Metadata>"]
    if timespan is not None:
        value, unit = timespan
        parts.append(
            "<Experiment><ExperimentBlocks><AcquisitionBlock><SubDimensionSetups>"
            "<TimeSeriesSetup><Interval><TimeSpan>"
            f"<Value>{value}</Value><DefaultUnitFormat>{unit}</DefaultUnitFormat>"
            "</TimeSpan></Interval></TimeSeriesSetup>"
            "</SubDimensionSetups></AcquisitionBlock></ExperimentBlocks></Experiment>"
        )
    parts.append("<Information><Image><Dimensions>")
    if channels is not None:
        parts.append(_czi_channels_xml(channels))
    if t_inner:
        parts.append("<T>" + t_inner + "</T>")
    parts.append("</Dimensions></Image></Information>")
    if display_channels is not None:
        parts.append("<DisplaySetting>" + _czi_channels_xml(display_channels) + "</DisplaySetting>")
    parts.append(extra)
    parts.append("</Metadata></ImageDocument>")
    return ET.fromstring("".join(parts))


# ---------------------------------------------------------------------------
# CZI calibration
# ---------------------------------------------------------------------------


class TestCziCalibration:
    def test_xyz_pixel_sizes(self):
        cal = get_calibration(_czi_xml("1.0e-6", "1.0e-6", "2.0e-6"))
        assert cal.pixel_size_x_um == pytest.approx(1.0)
        assert cal.pixel_size_y_um == pytest.approx(1.0)
        assert cal.z_step_um == pytest.approx(2.0)

    def test_xy_only_leaves_z_unknown(self):
        cal = get_calibration(_czi_xml("1.0e-6", "1.0e-6"))
        assert (cal.pixel_size_x_um, cal.pixel_size_y_um) == (
            pytest.approx(1.0),
            pytest.approx(1.0),
        )
        assert cal.z_step_um is None

    def test_no_metadata_leaves_all_unknown(self):
        assert get_calibration(ET.fromstring("<root/>")) == Calibration()

    def test_missing_x_keeps_y_and_z(self):
        cal = get_calibration(_czi_xml(y="2.0e-6", z="4.0e-6"))
        assert cal.pixel_size_x_um is None
        assert cal.pixel_size_y_um == pytest.approx(2.0)
        assert cal.z_step_um == pytest.approx(4.0)

    @pytest.mark.parametrize("bad", ["", "   ", "not-a-number", None])
    def test_blank_or_malformed_values_unknown(self, bad):
        root = _czi_xml("1.0e-6", "1.0e-6")
        extra = ET.SubElement(ET.SubElement(root, "Distance", {"Id": "Z"}), "Value")
        extra.text = bad
        cal = get_calibration(root)
        assert cal.z_step_um is None
        assert cal.pixel_size_x_um == pytest.approx(1.0)

    @pytest.mark.parametrize("bad", ["0", "-1.0e-6", "1e400", "nan", "inf"])
    def test_zero_negative_nonfinite_unknown(self, bad):
        cal = get_calibration(_czi_xml(bad, "1.0e-6"))
        assert cal.pixel_size_x_um is None
        assert cal.pixel_size_y_um == pytest.approx(1.0)

    def test_namespaced_lookup(self):
        ns = "http://www.zeiss.com/whatever"
        cal = get_calibration(_czi_xml("5.0e-7", "5.0e-7", ns=ns))
        assert cal.pixel_size_x_um == pytest.approx(0.5)
        assert cal.pixel_size_y_um == pytest.approx(0.5)

    @pytest.mark.parametrize("ns", [None, "http://www.zeiss.com/czi"])
    def test_scaling_items_ignores_decoy_distances(self, ns):
        def tag(name):
            return f"{{{ns}}}{name}" if ns else name

        root = ET.Element(tag("ImageDocument"))
        metadata = ET.SubElement(root, tag("Metadata"))
        scaling = ET.SubElement(metadata, tag("Scaling"))
        items = ET.SubElement(scaling, tag("Items"))
        items.append(_distance_element("X", "1.0e-6", ns=ns))
        items.append(_distance_element("Y", "2.0e-6", ns=ns))
        # Decoys appear after the real calibration, so a whole-tree
        # last-match-wins scan would let them override it.
        scaling.append(_distance_element("X", "9.0e-6", ns=ns))
        other = ET.SubElement(metadata, tag("Other"))
        other.append(_distance_element("Y", "8.0e-6", ns=ns))
        other.append(_distance_element("Z", "7.0e-6", ns=ns))

        cal = get_calibration(root)
        assert cal.pixel_size_x_um == pytest.approx(1.0)
        assert cal.pixel_size_y_um == pytest.approx(2.0)
        assert cal.z_step_um is None

    @pytest.mark.parametrize(
        "t_inner, expected",
        [
            (
                "<Positions><Interval><Start>0</Start><Increment>1.5</Increment>"
                "</Interval></Positions>",
                1.5,
            ),
            ("<Positions><List><Offsets>0 0.5 1.0 1.5</Offsets></List></Positions>", 0.5),
            ("<Positions><List><Offsets>0 2</Offsets></List></Positions>", 2.0),
        ],
    )
    def test_frame_interval_from_time_positions(self, t_inner, expected):
        cal = get_calibration(_czi_document_xml(t_inner=t_inner))
        assert cal.frame_interval_s == pytest.approx(expected)

    @pytest.mark.parametrize(
        "t_inner",
        [
            "<Positions><Interval><Start>0</Start></Interval></Positions>",
            "<Positions><Interval><Increment>0</Increment></Interval></Positions>",
            "<Positions><Interval><Increment>-1</Increment></Interval></Positions>",
            "<Positions><Interval><Increment>nan</Increment></Interval></Positions>",
            "<Positions><Interval><Increment>inf</Increment></Interval></Positions>",
            "<Positions><Interval><Increment>oops</Increment></Interval></Positions>",
            "<Positions><List><Offsets>0</Offsets></List></Positions>",
            "<Positions><List><Offsets>0 1 3</Offsets></List></Positions>",
            "<Positions><List><Offsets>0 -1 2</Offsets></List></Positions>",
            "<Positions><List><Offsets>0 oops 2</Offsets></List></Positions>",
        ],
    )
    def test_invalid_frame_interval_unknown(self, t_inner):
        assert czi_frame_interval_s(_czi_document_xml(t_inner=t_inner)) is None

    def test_frame_interval_ignores_decoy_time_positions(self):
        decoy = (
            "<Other><T><Positions><Interval><Increment>3</Increment></Interval>"
            "</Positions></T></Other>"
        )
        root = _czi_document_xml(extra=decoy)
        assert czi_frame_interval_s(root) is None

    def test_frame_interval_namespaced(self):
        root = _czi_document_xml(
            t_inner="<Positions><Interval><Increment>0.25</Increment></Interval></Positions>",
            namespace="urn:zeiss",
        )
        assert czi_frame_interval_s(root) == pytest.approx(0.25)

    @pytest.mark.parametrize(
        "value, unit, expected",
        [("2", "s", 2.0), ("500", "ms", 0.5), ("2", "min", 120.0)],
    )
    def test_setup_timespan_fallback_converts_units(self, value, unit, expected):
        root = _czi_document_xml(timespan=(value, unit))
        assert czi_frame_interval_s(root) == pytest.approx(expected)

    def test_setup_timespan_rejects_unknown_unit(self):
        assert czi_frame_interval_s(_czi_document_xml(timespan=("2", "fortnights"))) is None

    def test_channel_names_from_image_channels(self):
        root = _czi_document_xml(channels=["DAPI", "GFP"])
        assert czi_channel_names(root) == ["DAPI", "GFP"]

    def test_channel_names_ignore_display_setting_when_image_names_exist(self):
        root = _czi_document_xml(channels=["DAPI", "GFP"], display_channels=["wrong", "bad"])
        assert czi_channel_names(root) == ["DAPI", "GFP"]

    def test_channel_names_fallback_to_display_setting(self):
        root = _czi_document_xml(display_channels=["Cy5", "Bright"])
        assert czi_channel_names(root) == ["Cy5", "Bright"]

    def test_channel_names_missing_or_blank_unknown(self):
        assert czi_channel_names(ET.fromstring("<root/>")) is None
        assert czi_channel_names(_czi_document_xml(channels=[])) is None
        assert czi_channel_names(_czi_document_xml(channels=["DAPI", ""])) is None

    def test_channel_names_namespaced(self):
        root = _czi_document_xml(channels=["DAPI", "GFP"], namespace="urn:zeiss")
        assert czi_channel_names(root) == ["DAPI", "GFP"]


class TestLifCalibration:
    def test_xyz_reciprocals_time_ignored(self):
        cal = lif_calibration((4.0, 2.0, 0.5, 30.0))
        assert cal.pixel_size_x_um == pytest.approx(0.25)
        assert cal.pixel_size_y_um == pytest.approx(0.5)
        assert cal.z_step_um == pytest.approx(2.0)
        assert cal.frame_interval_s is None

    def test_frame_interval_from_time_scale(self):
        assert lif_frame_interval_s((4.0, 2.0, 0.5, 30.0)) == pytest.approx(1.0 / 30.0)

    @pytest.mark.parametrize("bad", [None, 0.0, -30.0, float("inf"), float("nan"), "oops"])
    def test_invalid_time_scale_unknown(self, bad):
        assert lif_frame_interval_s((4.0, 2.0, 0.5, bad)) is None

    def test_malformed_time_scale_unknown(self):
        assert lif_frame_interval_s(None) is None
        assert lif_frame_interval_s((4.0, 2.0, 0.5)) is None
        assert lif_frame_interval_s(5.0) is None

    def test_none_scale_unknown(self):
        assert lif_calibration(None) == Calibration()

    def test_partial_none_entries(self):
        cal = lif_calibration((4.0, None, None, None))
        assert cal.pixel_size_x_um == pytest.approx(0.25)
        assert cal.pixel_size_y_um is None
        assert cal.z_step_um is None

    @pytest.mark.parametrize("bad", [0.0, -2.0, float("inf"), float("nan")])
    def test_invalid_entries_unknown(self, bad):
        cal = lif_calibration((bad, 2.0, 0.5, 1.0))
        assert cal.pixel_size_x_um is None
        assert cal.pixel_size_y_um == pytest.approx(0.5)

    def test_malformed_scale_unknown(self):
        assert lif_calibration((1.0, 2.0)) == Calibration()

    def test_malformed_entries_unknown(self):
        cal = lif_calibration(("oops", 2.0, 0.5, 1.0))
        assert cal.pixel_size_x_um is None
        assert cal.pixel_size_y_um == pytest.approx(0.5)

    def test_non_iterable_scale_unknown(self):
        assert lif_calibration(5.0) == Calibration()


# ---------------------------------------------------------------------------
# CZI scene assembly
# ---------------------------------------------------------------------------


def _sczt_planes(scenes, t_range, z_range, c_range):
    planes = {}
    for s in scenes:
        for t in t_range:
            for z in z_range:
                for c in c_range:
                    planes[(s, t, z, c)] = _plane(s * 10000 + t * 1000 + z * 100 + c * 10)
    return planes


class TestReadCziScene:
    def test_single_scene_tzc_positions(self):
        planes = _sczt_planes([0], range(2), range(3), range(2))
        fake = FakeCzi("TCZYX", [{"T": (0, 2), "C": (0, 2), "Z": (0, 3)}], planes)
        out = read_czi_scene(fake, 0)
        assert out.shape == (2, 3, 2, Y, X)
        assert np.array_equal(out[1, 2, 1], planes[(0, 1, 2, 1)])
        assert fake.read_image_calls == [{}]

    def test_batch_read_matches_per_plane_path(self):
        planes = _sczt_planes([1], range(1, 3), range(2, 4), range(2, 4))
        shape = [{"S": (1, 2), "T": (1, 3), "C": (2, 4), "Z": (2, 4)}]
        batch_fake = FakeCzi("STCZYX", shape, planes)
        per_plane_fake = FakeCzi("STCZYX", shape, planes, batch_reads=False)
        batch_out = read_czi_scene(batch_fake, 1)
        plane_out = read_czi_scene(per_plane_fake, 1)
        assert batch_out.shape == plane_out.shape == (2, 2, 2, Y, X)
        assert batch_out.dtype == plane_out.dtype
        assert np.array_equal(batch_out, plane_out)
        assert len(batch_fake.read_image_calls) == 1
        assert len(per_plane_fake.read_image_calls) == 1 + 2 * 2 * 2

    def test_returned_dimension_order_drives_batch_assembly(self):
        planes = _sczt_planes([0], range(2), range(3), range(2))
        fake = FakeCzi(
            "TCZYX",
            [{"T": (0, 2), "C": (0, 2), "Z": (0, 3)}],
            planes,
            read_dim_order=["C", "X", "Y", "T", "Z"],
        )
        out = read_czi_scene(fake, 0)
        assert out.shape == (2, 3, 2, Y, X)
        for t in range(2):
            for z in range(3):
                for c in range(2):
                    assert np.array_equal(out[t, z, c], planes[(0, t, z, c)])

    def test_sparse_missing_plane_rejected(self):
        planes = {(0, 0, 0, 0): _plane(1), (0, 0, 2, 0): _plane(2)}
        fake = FakeCzi("CZYX", [{"C": (0, 1), "Z": (0, 3)}], planes)
        with pytest.raises(KeyError, match="No matching planes"):
            read_czi_scene(fake, 0)

    def test_unexpected_batch_dims_fall_back_to_per_plane(self):
        planes = _sczt_planes([0], range(1), range(2), range(1))

        class UnexpectedDimsCzi(FakeCzi):
            def read_image(self, **kwargs):
                if "Z" not in kwargs:
                    self.read_image_calls.append(dict(kwargs))
                    return (
                        np.zeros((3, Y, X), dtype=np.uint16),
                        [("Z", 3), ("Y", Y), ("X", X)],
                    )
                return super().read_image(**kwargs)

        fake = UnexpectedDimsCzi("CZYX", [{"C": (0, 1), "Z": (0, 2)}], planes)
        out = read_czi_scene(fake, 0)
        assert out.shape == (1, 2, 1, Y, X)
        assert np.array_equal(out[0, 1, 0], planes[(0, 0, 1, 0)])
        assert len(fake.read_image_calls) == 1 + 2

    def test_no_s_z_c_dimensions(self):
        fake = FakeCzi("YX", [{}], {(0, 0, 0, 0): _plane(5)})
        out = read_czi_scene(fake, 0)
        assert out.shape == (1, 1, 1, Y, X)
        assert np.array_equal(out[0, 0, 0], _plane(5))

    def test_nonzero_starts_use_real_coordinates(self):
        planes = _sczt_planes([1], range(1, 3), range(2, 4), range(2, 4))
        fake = FakeCzi(
            "STCZYX",
            [{"S": (1, 2), "T": (1, 3), "C": (2, 4), "Z": (2, 4)}],
            planes,
        )
        out = read_czi_scene(fake, 1)
        assert out.shape == (2, 2, 2, Y, X)
        assert np.array_equal(out[0, 0, 0], planes[(1, 1, 2, 2)])
        assert np.array_equal(out[1, 1, 1], planes[(1, 2, 3, 3)])

    def test_heterogeneous_scenes_use_own_ranges(self):
        planes = {(0, 0, 0, 0): _plane(1), (0, 0, 1, 0): _plane(2), (2, 0, 0, 0): _plane(3)}
        fake = FakeCzi(
            "SCZYX",
            [{"S": (0, 1), "C": (0, 1), "Z": (0, 2)}, {"S": (2, 3), "C": (0, 1), "Z": (0, 1)}],
            planes,
        )
        assert read_czi_scene(fake, 0).shape == (1, 2, 1, Y, X)
        assert read_czi_scene(fake, 2).shape == (1, 1, 1, Y, X)
        with pytest.raises(ValueError, match="No shape entry covers scene 1"):
            read_czi_scene(fake, 1)

    def test_singleton_spatial_axes_survive(self):
        planes = {(0, 0, 0, 0): _plane(9, h=1, w=X)}
        fake = FakeCzi("YX", [{}], planes)
        out = read_czi_scene(fake, 0)
        assert out.shape == (1, 1, 1, 1, X)

    def test_unsupported_view_rejected(self):
        fake = FakeCzi("SVCZYX", [{"S": (0, 1), "V": (0, 2), "C": (0, 1), "Z": (0, 1)}], {})
        with pytest.raises(ValueError, match="Unsupported dimension 'V'"):
            read_czi_scene(fake, 0)

    def test_empty_image_interval_rejected(self):
        fake = FakeCzi("SCZYX", [{"S": (0, 1), "C": (0, 1), "Z": (0, 0)}], {})
        with pytest.raises(ValueError, match="empty Z interval"):
            read_czi_scene(fake, 0)

    def test_rgb_samples_rejected(self):
        fake = FakeCzi("SCZYX", [{"S": (0, 1), "C": (0, 1), "Z": (0, 1), "A": (0, 3)}], {})
        with pytest.raises(ValueError, match="Unsupported dimension 'A'"):
            read_czi_scene(fake, 0)

    def test_mixed_plane_dtypes_promoted_losslessly(self):
        low = np.array([[1, 255], [0, 7]], dtype=np.uint8)
        high = np.array([[300, 65535], [2, 42]], dtype=np.uint16)
        planes = {(0, 0, 0, 0): low, (0, 0, 1, 0): high}
        fake = FakeCzi("CZYX", [{"C": (0, 1), "Z": (0, 2)}], planes)
        out = read_czi_scene(fake, 0)
        assert out.dtype == np.dtype(np.uint16)
        assert np.array_equal(out[0, 0, 0], low)
        assert np.array_equal(out[0, 1, 0], high)

    def test_mixed_dtypes_without_lossless_common_type_rejected(self):
        planes = {
            (0, 0, 0, 0): np.array([[1, 2]], dtype=np.int64),
            (0, 0, 1, 0): np.array([[3, 4]], dtype=np.uint64),
        }
        fake = FakeCzi("CZYX", [{"C": (0, 1), "Z": (0, 2)}], planes)
        with pytest.raises(ValueError, match="lossless common dtype"):
            read_czi_scene(fake, 0)


class TestReadCziMosaic:
    def _mosaic_fake(self):
        mosaic = {}
        for s in (0, 1):
            for z in range(2):
                mosaic[(s, 0, z, 0)] = _plane(s * 1000 + z * 100 + 7, h=5, w=8)
        return FakeCzi(
            "STCZYX",
            [{"S": (0, 2), "T": (0, 1), "C": (0, 1), "Z": (0, 2), "M": (0, 4)}],
            mosaic=mosaic,
            bboxes={0: FakeBBox(0, 0, 8, 5), 1: FakeBBox(100, 200, 8, 5)},
        )

    def test_each_scene_uses_own_bounding_box(self):
        fake = self._mosaic_fake()
        out0 = read_czi_mosaic_scene(fake, 0, fake.dims, fake.get_dims_shape()[0])
        out1 = read_czi_mosaic_scene(fake, 1, fake.dims, fake.get_dims_shape()[0])
        assert out0.shape == (1, 2, 1, 5, 8)
        assert np.array_equal(out1[0, 1, 0], fake._mosaic[(1, 0, 1, 0)])
        regions = [c["region"] for c in fake.mosaic_calls if c.get("S") == 1]
        assert regions and all(r == (100, 200, 8, 5) for r in regions)
        assert all(c.get("S") == 1 for c in fake.mosaic_calls[2:])

    def test_unknown_scene_bbox_rejected(self):
        fake = self._mosaic_fake()
        with pytest.raises(ValueError, match="No mosaic bounding box for scene 5"):
            read_czi_mosaic_scene(fake, 5, fake.dims, fake.get_dims_shape()[0])

    def test_list_bboxes_rejected(self):
        fake = self._mosaic_fake()
        fake._bboxes = [FakeBBox(0, 0, 8, 5)]
        with pytest.raises(ValueError, match="scene-keyed"):
            read_czi_mosaic_scene(fake, 0, fake.dims, fake.get_dims_shape()[0])

    def test_mosaic_without_s_uses_whole_mosaic_box(self):
        mosaic = {(0, 0, z, 0): _plane(z, h=5, w=8) for z in range(2)}
        fake = FakeCzi(
            "TCZYX",
            [{"T": (0, 1), "C": (0, 1), "Z": (0, 2), "M": (0, 3)}],
            mosaic=mosaic,
            whole_bbox=FakeBBox(10, 20, 8, 5),
        )
        out = read_czi_mosaic_scene(fake, None, fake.dims, fake.get_dims_shape()[0])
        assert out.shape == (1, 2, 1, 5, 8)
        assert all(c["region"] == (10, 20, 8, 5) for c in fake.mosaic_calls)

    def test_mixed_mosaic_plane_dtypes_promoted_losslessly(self):
        low = np.array([[1, 255], [0, 7]], dtype=np.uint8)
        high = np.array([[300, 65535], [2, 42]], dtype=np.uint16)
        mosaic = {(0, 0, 0, 0): low, (0, 0, 1, 0): high}
        fake = FakeCzi(
            "CZYX",
            [{"C": (0, 1), "Z": (0, 2), "M": (0, 1)}],
            mosaic=mosaic,
            whole_bbox=FakeBBox(0, 0, 2, 2),
        )
        out = read_czi_mosaic_scene(fake, None, fake.dims, fake.get_dims_shape()[0])
        assert out.dtype == np.dtype(np.uint16)
        assert np.array_equal(out[0, 0, 0], low)
        assert np.array_equal(out[0, 1, 0], high)


class TestProcessCzi:
    def test_homogeneous_multi_scene_writes_each_scene(self, tmp_path):
        planes = _sczt_planes([0, 1, 2], range(1), range(2), range(1))
        fake = FakeCzi(
            "STCZYX",
            [{"S": (0, 3), "T": (0, 1), "C": (0, 1), "Z": (0, 2)}],
            planes,
            meta=_czi_xml("1.0e-6", "2.0e-6", "3.0e-6"),
        )
        params = ExportParams(output_dir=tmp_path, bit_depth=16)
        with patch("czi2tif.read.CziFile", return_value=fake):
            process_czi(tmp_path / "sample.czi", params)
        # One homogeneous shape dict reused for scenes 0..2 (never indexed).
        for scene in (0, 1, 2):
            path = tmp_path / f"sample_{scene}.tif"
            assert path.exists()
            with TiffFile(path) as tf:
                # Singleton T/C series axes are squeezed by the writer, but the
                # ImageJ slice count and Z spacing survive.
                assert tf.series[0].axes == "ZYX"
                assert tf.series[0].shape == (2, Y, X)
                assert tf.imagej_metadata["slices"] == 2
                assert tf.imagej_metadata["spacing"] == pytest.approx(3.0)
                assert tf.pages[0].tags["XResolution"].value == (1, 1)
                assert tf.pages[0].tags["YResolution"].value == (1, 2)
                data = np.asarray(tf.asarray()).reshape(1, 2, 1, Y, X)
                assert np.array_equal(data[0, 1, 0], planes[(scene, 0, 1, 0)])

    def test_scene_range_starting_at_one(self, tmp_path):
        planes = _sczt_planes([1], range(1), range(1), range(1))
        fake = FakeCzi("SCYX", [{"S": (1, 2), "C": (0, 1)}], planes)
        params = ExportParams(output_dir=tmp_path, bit_depth=16)
        with patch("czi2tif.read.CziFile", return_value=fake):
            process_czi(tmp_path / "s.czi", params)
        assert (tmp_path / "s_1.tif").exists()

    def test_mosaic_and_plain_scenes_share_pipeline(self, tmp_path):
        mosaic = {(1, 0, 0, 0): _plane(42, h=5, w=8)}
        planes = {(0, 0, 0, 0): _plane(1)}
        fake = FakeCzi(
            "STCZYX",
            [
                {"S": (0, 1), "T": (0, 1), "C": (0, 1), "Z": (0, 1)},
                {"S": (1, 2), "T": (0, 1), "C": (0, 1), "Z": (0, 1), "M": (0, 2)},
            ],
            planes=planes,
            mosaic=mosaic,
            bboxes={1: FakeBBox(0, 0, 8, 5)},
        )
        params = ExportParams(output_dir=tmp_path, bit_depth=16)
        with patch("czi2tif.read.CziFile", return_value=fake):
            process_czi(tmp_path / "mix.czi", params)
        assert (tmp_path / "mix_0.tif").exists()
        assert (tmp_path / "mix_1.tif").exists()
        with TiffFile(tmp_path / "mix_1.tif") as tf:
            assert tf.series[0].axes == "YX"
            assert tf.series[0].shape == (5, 8)
            assert np.array_equal(
                tf.asarray(),
                _plane(42, h=5, w=8),
            )

    def test_single_tile_m_flag_false_uses_plain_reader(self, tmp_path):
        planes = {(0, 0, 0, 0): _plane(7)}
        fake = FakeCzi(
            "SMCYX",
            [{"S": (0, 1), "M": (0, 1), "C": (0, 1)}],
            planes=planes,
            is_mosaic_flag=False,
        )
        params = ExportParams(output_dir=tmp_path, bit_depth=16)
        with patch("czi2tif.read.CziFile", return_value=fake):
            process_czi(tmp_path / "tile.czi", params)
        assert fake.mosaic_calls == []
        with TiffFile(tmp_path / "tile_0.tif") as tf:
            assert np.array_equal(tf.asarray(), _plane(7))

    def test_single_tile_m_flag_true_uses_mosaic_reader(self, tmp_path):
        mosaic = {(0, 0, 0, 0): _plane(9)}
        fake = FakeCzi(
            "MCYX",
            [{"M": (0, 1), "C": (0, 1)}],
            mosaic=mosaic,
            whole_bbox=FakeBBox(0, 0, X, Y),
            is_mosaic_flag=True,
        )
        params = ExportParams(output_dir=tmp_path, bit_depth=16)
        with patch("czi2tif.read.CziFile", return_value=fake):
            process_czi(tmp_path / "tile.czi", params)
        assert fake.mosaic_calls
        with TiffFile(tmp_path / "tile_0.tif") as tf:
            assert np.array_equal(tf.asarray(), _plane(9))

    def test_time_series_writes_finterval_and_channel_labels(self, tmp_path):
        t_inner = "<Positions><Interval><Increment>0.5</Increment></Interval></Positions>"
        fake = FakeCzi(
            "TCZYX",
            [{"T": (0, 2), "C": (0, 2), "Z": (0, 1)}],
            _sczt_planes([0], range(2), range(1), range(2)),
            meta=_czi_document_xml(t_inner=t_inner, channels=["DAPI", "GFP"]),
        )
        params = ExportParams(output_dir=tmp_path, bit_depth=16)
        with patch("czi2tif.read.CziFile", return_value=fake):
            process_czi(tmp_path / "time.czi", params)
        with TiffFile(tmp_path / "time_0.tif") as tf:
            assert tf.imagej_metadata["finterval"] == pytest.approx(0.5)
            assert tf.imagej_metadata["Labels"] == ["DAPI", "GFP"]

    def test_single_timepoint_omits_finterval_but_keeps_labels(self, tmp_path):
        t_inner = "<Positions><Interval><Increment>0.5</Increment></Interval></Positions>"
        fake = FakeCzi(
            "TCZYX",
            [{"T": (0, 1), "C": (0, 2), "Z": (0, 1)}],
            _sczt_planes([0], range(1), range(1), range(2)),
            meta=_czi_document_xml(t_inner=t_inner, channels=["DAPI", "GFP"]),
        )
        params = ExportParams(output_dir=tmp_path, bit_depth=16)
        with patch("czi2tif.read.CziFile", return_value=fake):
            process_czi(tmp_path / "single.czi", params)
        with TiffFile(tmp_path / "single_0.tif") as tf:
            assert "finterval" not in tf.imagej_metadata
            assert tf.imagej_metadata["Labels"] == ["DAPI", "GFP"]

    def test_incomplete_channel_names_omit_labels(self, tmp_path):
        fake = FakeCzi(
            "TCZYX",
            [{"T": (0, 1), "C": (0, 2), "Z": (0, 1)}],
            _sczt_planes([0], range(1), range(1), range(2)),
            meta=_czi_document_xml(channels=["DAPI", ""]),
        )
        params = ExportParams(output_dir=tmp_path, bit_depth=16)
        with patch("czi2tif.read.CziFile", return_value=fake):
            process_czi(tmp_path / "unnamed.czi", params)
        with TiffFile(tmp_path / "unnamed_0.tif") as tf:
            assert "Labels" not in tf.imagej_metadata


# ---------------------------------------------------------------------------
# LIF fakes and tests
# ---------------------------------------------------------------------------

LifDims = namedtuple("Dims", "x y z t m")


class FakeLifImage:
    def __init__(
        self, name, nx, ny, nz, nt, channels, scale, base=0, display_dims=(1, 2), n_mosaic=1
    ):
        self.name = name
        self.dims = LifDims(nx, ny, nz, nt, n_mosaic)
        self.display_dims = display_dims
        self.channels = channels
        self.scale = scale
        self._base = base
        self.calls = []

    def get_frame(self, z=0, t=0, c=0, m=0):
        self.calls.append((z, t, c, m))
        value = self._base + t * 1000 + z * 100 + c * 10
        return _plane(value, h=self.dims.y, w=self.dims.x)


class FakeLifFile:
    def __init__(self, images):
        self._images = images

    def get_iter_image(self):
        return iter(self._images)


def _process_lif_tmp(images, tmp_path, **params_kwargs):
    lif = FakeLifFile(images)
    params = ExportParams(output_dir=tmp_path, bit_depth=16, **params_kwargs)
    with patch("czi2tif.read.LifFile", return_value=lif):
        process_lif(tmp_path / "sample.lif", params)
    return lif


class TestProcessLif:
    def test_all_tzc_frames_exported_once(self, tmp_path):
        image = FakeLifImage("cells", X, Y, nz=2, nt=2, channels=2, scale=(4.0, 2.0, 0.5, 30.0))
        _process_lif_tmp([image], tmp_path)
        out = tmp_path / "sample_0_cells.tif"
        assert out.exists()
        with TiffFile(out) as tf:
            data = tf.asarray()
            assert data.shape == (2, 2, 2, Y, X)
            assert np.array_equal(data[1, 1, 1], _plane(1000 + 100 + 10))
            assert tf.pages[0].tags["XResolution"].value == (4, 1)
            assert tf.pages[0].tags["YResolution"].value == (2, 1)
            assert tf.imagej_metadata["spacing"] == 2.0
        # Every supported frame requested exactly once.
        assert sorted(image.calls) == sorted(
            (z, t, c, 0) for t in range(2) for z in range(2) for c in range(2)
        )

    def test_single_channel_single_plane(self, tmp_path):
        image = FakeLifImage("flat", 5, 7, nz=1, nt=1, channels=1, scale=None)
        _process_lif_tmp([image], tmp_path)
        with TiffFile(tmp_path / "sample_0_flat.tif") as tf:
            # All-singleton T/Z/C collapses to plain 2D output.
            assert tf.series[0].axes == "YX"
            assert np.array_equal(tf.asarray(), _plane(0, h=7, w=5))

    def test_duplicate_names_disambiguated_by_index(self, tmp_path):
        images = [FakeLifImage("same", X, Y, 1, 1, 1, scale=None, base=i * 50) for i in range(2)]
        _process_lif_tmp(images, tmp_path)
        assert (tmp_path / "sample_0_same.tif").exists()
        assert (tmp_path / "sample_1_same.tif").exists()

    def test_traversal_name_sanitized(self, tmp_path):
        image = FakeLifImage("../../evil", X, Y, 1, 1, 1, scale=None)
        _process_lif_tmp([image], tmp_path)
        produced = list(tmp_path.iterdir())
        assert len(produced) == 1
        # No path separators survive; the file lands inside the output root.
        assert "/" not in produced[0].name and "\\" not in produced[0].name
        assert produced[0].resolve().parent == tmp_path.resolve()

    def test_tiled_image_rejected(self, tmp_path):
        image = FakeLifImage("tiled", X, Y, 1, 1, 1, scale=None, n_mosaic=4)
        with patch("czi2tif.read.LifFile", return_value=FakeLifFile([image])):
            with pytest.raises(ValueError, match="tiled"):
                process_lif(tmp_path / "t.lif", ExportParams(output_dir=tmp_path, bit_depth=16))
        assert list(tmp_path.iterdir()) == []

    def test_atypical_display_dims_rejected(self, tmp_path):
        image = FakeLifImage("weird", X, Y, 1, 1, 1, scale=None, display_dims=(1, 3))
        with patch("czi2tif.read.LifFile", return_value=FakeLifFile([image])):
            with pytest.raises(ValueError, match="display dimensions"):
                process_lif(tmp_path / "t.lif", ExportParams(output_dir=tmp_path, bit_depth=16))

    def test_partial_scales_leave_axes_unknown(self, tmp_path):
        image = FakeLifImage("p", X, Y, 1, 1, 1, scale=(None, 2.0, None, None))
        _process_lif_tmp([image], tmp_path)
        with TiffFile(tmp_path / "sample_0_p.tif") as tf:
            assert tf.pages[0].tags["XResolution"].value == (1, 1)

    def test_time_series_writes_finterval_from_time_scale(self, tmp_path):
        image = FakeLifImage("movie", X, Y, nz=1, nt=2, channels=1, scale=(4.0, 2.0, 0.5, 10.0))
        _process_lif_tmp([image], tmp_path)
        with TiffFile(tmp_path / "sample_0_movie.tif") as tf:
            assert tf.imagej_metadata["finterval"] == pytest.approx(0.1)

    def test_single_timepoint_omits_finterval(self, tmp_path):
        image = FakeLifImage("one", X, Y, nz=1, nt=1, channels=1, scale=(4.0, 2.0, 0.5, 10.0))
        _process_lif_tmp([image], tmp_path)
        with TiffFile(tmp_path / "sample_0_one.tif") as tf:
            assert "finterval" not in tf.imagej_metadata

    @pytest.mark.parametrize("bad", [None, 0.0, -30.0, float("inf"), float("nan"), "oops"])
    def test_invalid_time_scale_omits_finterval(self, tmp_path, bad):
        image = FakeLifImage("bad", X, Y, nz=1, nt=2, channels=1, scale=(4.0, 2.0, 0.5, bad))
        _process_lif_tmp([image], tmp_path)
        with TiffFile(tmp_path / "sample_0_bad.tif") as tf:
            assert "finterval" not in tf.imagej_metadata

    def test_mixed_frame_dtypes_promoted_without_corruption(self, tmp_path):
        image = FakeLifImage("mixed", 2, 2, nz=2, nt=1, channels=1, scale=None)
        frames = {
            0: np.array([[1, 2], [3, 4]], dtype=np.uint8),
            1: np.array([[300, 400], [500, 60000]], dtype=np.uint16),
        }
        image.get_frame = lambda z=0, t=0, c=0, m=0: frames[z]
        _process_lif_tmp([image], tmp_path)
        with TiffFile(tmp_path / "sample_0_mixed.tif") as tf:
            data = np.asarray(tf.asarray()).reshape(1, 2, 1, 2, 2)
            assert data.dtype == np.dtype(np.uint16)
            assert np.array_equal(data[0, 0, 0], frames[0])
            assert np.array_equal(data[0, 1, 0], frames[1])

    def test_mixed_dtypes_without_lossless_common_type_rejected(self, tmp_path):
        image = FakeLifImage("mixed", 2, 2, nz=2, nt=1, channels=1, scale=None)
        frames = {
            0: np.array([[1, 2], [3, 4]], dtype=np.int64),
            1: np.array([[5, 6], [7, 8]], dtype=np.uint64),
        }
        image.get_frame = lambda z=0, t=0, c=0, m=0: frames[z]
        with patch("czi2tif.read.LifFile", return_value=FakeLifFile([image])):
            with pytest.raises(ValueError, match="lossless common dtype"):
                process_lif(
                    tmp_path / "sample.lif", ExportParams(output_dir=tmp_path, bit_depth=16)
                )
        assert list(tmp_path.iterdir()) == []

    def test_long_image_name_keeps_prefix_and_index(self, tmp_path):
        image = FakeLifImage("n" * 200, X, Y, 1, 1, 1, scale=None)
        _process_lif_tmp([image], tmp_path)
        produced = list(tmp_path.glob("*.tif"))
        assert len(produced) == 1
        assert produced[0].name.startswith("sample_0_")
        assert len(produced[0].stem) <= 120

    def test_long_stem_and_names_keep_distinct_indices(self, tmp_path):
        stem = "s" * 200
        images = [
            FakeLifImage("a" * 200, X, Y, 1, 1, 1, scale=None, base=0),
            FakeLifImage("b" * 200, X, Y, 1, 1, 1, scale=None, base=50),
        ]
        with patch("czi2tif.read.LifFile", return_value=FakeLifFile(images)):
            process_lif(
                tmp_path / f"{stem}.lif",
                ExportParams(output_dir=tmp_path, bit_depth=16),
            )
        produced = sorted(p.name for p in tmp_path.glob("*.tif"))
        assert len(produced) == 2
        assert len(set(produced)) == 2
        for index in (0, 1):
            matches = [name for name in produced if f"_{index}_" in name]
            assert len(matches) == 1
            assert len(matches[0]) <= 124


class TestProcessFile:
    def test_dispatch_czi(self, tmp_path):
        fake = FakeCzi("YX", [{}], {(0, 0, 0, 0): _plane(1)})
        params = ExportParams(output_dir=tmp_path, bit_depth=16)
        with patch("czi2tif.read.CziFile", return_value=fake):
            process_file(tmp_path / "a.czi", params)
        assert (tmp_path / "a_0.tif").exists()

    def test_dispatch_case_insensitive(self, tmp_path):
        fake = FakeCzi("YX", [{}], {(0, 0, 0, 0): _plane(1)})
        params = ExportParams(output_dir=tmp_path, bit_depth=16)
        with patch("czi2tif.read.CziFile", return_value=fake):
            process_file(path=str(tmp_path / "A.CZI"), export_params=params)
        assert (tmp_path / "A_0.tif").exists()

    def test_dispatch_lif(self, tmp_path):
        image = FakeLifImage("i", X, Y, 1, 1, 1, scale=None)
        params = ExportParams(output_dir=tmp_path, bit_depth=16)
        with patch("czi2tif.read.LifFile", return_value=FakeLifFile([image])):
            process_file(tmp_path / "b.lif", params)
        assert (tmp_path / "b_0_i.tif").exists()

    def test_unsupported_format(self, tmp_path):
        params = ExportParams(output_dir=tmp_path, bit_depth=16)
        with pytest.raises(ValueError, match="Unsupported file format"):
            process_file(tmp_path / "c.txt", params)


class TestDimensionErrors:
    def test_inverted_interval_rejected(self, tmp_path):
        fake = FakeCzi("SCYX", [{"S": (2, 1), "C": (0, 1)}], {})
        with patch("czi2tif.read.CziFile", return_value=fake):
            with pytest.raises(ValueError, match="Invalid S interval"):
                process_czi(tmp_path / "bad.czi", ExportParams(output_dir=tmp_path, bit_depth=16))

    def test_multiple_shapes_without_s_dimension_rejected(self, tmp_path):
        fake = FakeCzi("CYX", [{}, {}], {})
        with patch("czi2tif.read.CziFile", return_value=fake):
            with pytest.raises(ValueError, match="no S dimension"):
                process_czi(tmp_path / "bad.czi", ExportParams(output_dir=tmp_path, bit_depth=16))

    def test_s_dimension_without_intervals_rejected(self, tmp_path):
        fake = FakeCzi("SCYX", [{"C": (0, 1)}], {})
        with patch("czi2tif.read.CziFile", return_value=fake):
            with pytest.raises(ValueError, match="no scene intervals"):
                process_czi(tmp_path / "bad.czi", ExportParams(output_dir=tmp_path, bit_depth=16))

    def test_under_constrained_read_rejected(self):
        class WideCzi(FakeCzi):
            def read_image(self, **kwargs):
                return np.zeros((2, Y, X), dtype=np.uint16), [("Z", 2), ("Y", Y), ("X", X)]

        fake = WideCzi("SCZYX", [{"S": (0, 1), "C": (0, 1), "Z": (0, 1)}], {})
        with pytest.raises(ValueError, match="Under-constrained"):
            read_czi_scene(fake, 0)

    def test_mosaic_scene_via_plain_reader_rejected(self):
        fake = FakeCzi(
            "SMCZYX",
            [{"S": (0, 1), "M": (0, 2), "C": (0, 1), "Z": (0, 1)}],
            mosaic={(0, 0, 0, 0): _plane(1)},
            bboxes={0: FakeBBox(0, 0, X, Y)},
        )
        with pytest.raises(ValueError, match="is a mosaic"):
            read_czi_scene(fake, 0)

    def test_multi_tile_m_with_non_mosaic_flag_rejected(self):
        fake = FakeCzi(
            "SMCYX",
            [{"S": (0, 1), "M": (0, 2), "C": (0, 1)}],
            {(0, 0, 0, 0): _plane(1)},
            is_mosaic_flag=False,
        )
        with pytest.raises(ValueError, match="dispatched as non-mosaic"):
            read_czi_scene(fake, 0)

    def test_mosaic_without_scene_or_entry_rejected(self):
        fake = FakeCzi("MCYX", [{"M": (0, 1), "C": (0, 1)}], {})
        with pytest.raises(ValueError, match="requires a scene ID"):
            read_czi_mosaic_scene(fake, None)

    def test_empty_lif_writes_nothing(self, tmp_path):
        with patch("czi2tif.read.LifFile", return_value=FakeLifFile([])):
            process_lif(tmp_path / "empty.lif", ExportParams(output_dir=tmp_path, bit_depth=16))
        assert list(tmp_path.iterdir()) == []

    def test_invalid_lif_dimensions_rejected(self, tmp_path):
        image = FakeLifImage("bad", X, Y, 1, 1, 1, scale=None)
        image.dims = LifDims(X, Y, 0, 1, 1)
        with patch("czi2tif.read.LifFile", return_value=FakeLifFile([image])):
            with pytest.raises(ValueError, match="invalid z size"):
                process_lif(tmp_path / "b.lif", ExportParams(output_dir=tmp_path, bit_depth=16))

    def test_non_2d_lif_frame_rejected(self, tmp_path):
        image = FakeLifImage("rgb", X, Y, 1, 1, 1, scale=None)
        image.get_frame = lambda z=0, t=0, c=0, m=0: np.zeros((Y, X, 3), dtype=np.uint8)
        with patch("czi2tif.read.LifFile", return_value=FakeLifFile([image])):
            with pytest.raises(ValueError, match="non-2D frame"):
                process_lif(tmp_path / "b.lif", ExportParams(output_dir=tmp_path, bit_depth=16))

    def test_inconsistent_lif_frames_rejected(self, tmp_path):
        image = FakeLifImage("ragged", X, Y, 2, 1, 1, scale=None)
        frames = {0: _plane(1), 1: _plane(2, h=Y + 1)}
        image.get_frame = lambda z=0, t=0, c=0, m=0: frames[z]
        with patch("czi2tif.read.LifFile", return_value=FakeLifFile([image])):
            with pytest.raises(ValueError, match="inconsistent frame shape"):
                process_lif(tmp_path / "b.lif", ExportParams(output_dir=tmp_path, bit_depth=16))

    def test_inconsistent_czi_planes_rejected(self):
        class RaggedCzi(FakeCzi):
            def read_image(self, **kwargs):
                z = kwargs.get("Z", 0)
                h = Y if z == 0 else Y + 1
                plane = _plane(z, h=h)
                return plane.reshape(1, 1, h, X), [("C", 1), ("Z", 1), ("Y", h), ("X", X)]

        fake = RaggedCzi("CZYX", [{"C": (0, 1), "Z": (0, 2)}], {})
        with pytest.raises(ValueError, match="Inconsistent plane shape"):
            read_czi_scene(fake, 0)

    def test_bare_string_dimension_labels_accepted(self):
        class StringLabelCzi(FakeCzi):
            def read_image(self, **kwargs):
                plane = _plane(3)
                return plane.reshape(1, 1, Y, X), ["C", "Z", "Y", "X"]

        fake = StringLabelCzi("CZYX", [{"C": (0, 1), "Z": (0, 1)}], {})
        out = read_czi_scene(fake, 0)
        assert out.shape == (1, 1, 1, Y, X)

    def test_label_shape_mismatch_rejected(self):
        class MismatchedCzi(FakeCzi):
            def read_image(self, **kwargs):
                return _plane(3), [("Y", Y)]

        fake = MismatchedCzi("YX", [{}], {})
        with pytest.raises(ValueError, match="do not match"):
            read_czi_scene(fake, 0)

    def test_missing_yx_labels_rejected(self):
        class NoYXCCzi(FakeCzi):
            def read_image(self, **kwargs):
                return np.zeros((2, 2), dtype=np.uint16), [("C", 2), ("Z", 1)]

        fake = NoYXCCzi("CZYX", [{"C": (0, 2), "Z": (0, 1)}], {})
        with pytest.raises(ValueError, match="no Y/X image plane"):
            read_czi_scene(fake, 0)

    def test_homogeneous_scene_out_of_range_rejected(self):
        fake = FakeCzi("SCYX", [{"S": (0, 2), "C": (0, 1)}], {})
        with pytest.raises(ValueError, match="outside homogeneous scene range"):
            read_czi_scene(fake, 5)

    def test_entry_without_s_skipped_in_heterogeneous_lookup(self):
        planes = {(2, 0, 0, 0): _plane(3)}
        fake = FakeCzi(
            "SCYX",
            [{"C": (0, 1)}, {"S": (2, 3), "C": (0, 1)}],
            planes,
        )
        out = read_czi_scene(fake, 2)
        assert out.shape == (1, 1, 1, Y, X)

    def test_empty_m_range_treated_as_non_mosaic(self):
        fake = FakeCzi(
            "SMCYX", [{"S": (0, 1), "M": (0, 0), "C": (0, 1)}], {(0, 0, 0, 0): _plane(4)}
        )
        out = read_czi_scene(fake, 0)
        assert np.array_equal(out[0, 0, 0], _plane(4))

    def test_singleton_unsupported_dimension_ignored(self):
        fake = FakeCzi(
            "SVCYX", [{"S": (0, 1), "V": (0, 1), "C": (0, 1)}], {(0, 0, 0, 0): _plane(4)}
        )
        out = read_czi_scene(fake, 0)
        assert np.array_equal(out[0, 0, 0], _plane(4))

    def test_dim_in_dims_string_but_missing_from_shape(self):
        # Shape dict without T while dims declare T: single implicit plane.
        planes = {(0, 0, 0, 0): _plane(6)}
        fake = FakeCzi("STCYX", [{"S": (0, 1), "C": (0, 1)}], planes)
        out = read_czi_scene(fake, 0)
        assert np.array_equal(out[0, 0, 0], _plane(6))

    def test_non_2d_mosaic_plane_rejected(self):
        fake = FakeCzi(
            "SCYX",
            [{"S": (0, 1), "C": (0, 1), "M": (0, 1)}],
            mosaic={(0, 0, 0, 0): _plane(1)},
            bboxes={0: FakeBBox(0, 0, X, Y)},
        )
        fake.read_mosaic = lambda region=None, scale_factor=1, **k: np.zeros((2, 5, 8))
        with pytest.raises(ValueError, match="2D mosaic plane"):
            read_czi_mosaic_scene(fake, 0, fake.dims, fake.get_dims_shape()[0])

    def test_inconsistent_mosaic_planes_rejected(self):
        class RaggedMosaic(FakeCzi):
            def read_mosaic(self, region=None, scale_factor=1, **kwargs):
                z = kwargs.get("Z", 0)
                w = 8 if z == 0 else 9
                return _plane(z, h=5, w=w)[np.newaxis, :, :]

        fake = RaggedMosaic(
            "SCZYX",
            [{"S": (0, 1), "C": (0, 1), "Z": (0, 2), "M": (0, 1)}],
            bboxes={0: FakeBBox(0, 0, 8, 5)},
        )
        with pytest.raises(ValueError, match="Inconsistent mosaic plane"):
            read_czi_mosaic_scene(fake, 0, fake.dims, fake.get_dims_shape()[0])

    def test_mosaic_shape_lookup_without_explicit_entry(self):
        mosaic = {(0, 0, 0, 0): _plane(11, h=5, w=8)}
        fake = FakeCzi(
            "SCYX",
            [{"S": (0, 1), "C": (0, 1), "M": (0, 1)}],
            mosaic=mosaic,
            bboxes={0: FakeBBox(1, 2, 8, 5)},
        )
        out = read_czi_mosaic_scene(fake, 0)
        assert out.shape == (1, 1, 1, 5, 8)
        assert fake.mosaic_calls[0]["region"] == (1, 2, 8, 5)

    def test_mosaic_scene_required_when_s_present(self):
        fake = FakeCzi(
            "SCYX",
            [{"S": (0, 1), "C": (0, 1), "M": (0, 1)}],
            bboxes={0: FakeBBox(0, 0, 8, 5)},
        )
        with pytest.raises(ValueError, match="no scene was selected"):
            read_czi_mosaic_scene(fake, None, fake.dims, fake.get_dims_shape()[0])
