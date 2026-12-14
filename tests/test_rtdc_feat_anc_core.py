import h5py
import numpy as np
import pytest

import dclab
from dclab.rtdc_dataset.feat_anc_core.ancillary_feature import (
    AncillaryFeature, BadFeatureSizeWarning)

from helper_methods import example_data_dict, retrieve_data, calltracker


@pytest.fixture
def fake_af_cleanup_fixture():
    """Fixture used to set up and cleanup some fake ancillary features"""
    # code run before the test
    # set the method calls of our shared method to zero (just in case)
    shared_fake_af_method.calls = 0
    # setup fake ancillary features
    af1, af2 = setup_fake_af()
    # variables yielded (input) to the test, then the test is run
    yield af1, af2
    # code run after the test
    # set the method calls of our shared method to zero
    shared_fake_af_method.calls = 0
    # remove our fake ancillary feature instances from the registry
    AncillaryFeature.features.remove(af1)
    AncillaryFeature.features.remove(af2)
    AncillaryFeature.feature_names.remove(af1.feature_name)
    AncillaryFeature.feature_names.remove(af2.feature_name)


@calltracker
def shared_fake_af_method(rtdc_ds):
    """An example of an `AncillaryFeature.method` that is used to calculate two
    different ancillary features.
    """
    cw = rtdc_ds.config["setup"]["channel width"]
    data_dict = {
        "userdef1": np.arange(1, len(rtdc_ds) + 1) * cw,
        "userdef2": np.arange(1, len(rtdc_ds) + 1) * cw * 2
    }
    return data_dict


def setup_fake_af():
    """Creates some example ancillary features"""
    af1 = AncillaryFeature(feature_name="userdef1",
                           method=shared_fake_af_method,
                           req_config=[["setup", ["channel width"]]])
    af2 = AncillaryFeature(feature_name="userdef2",
                           method=shared_fake_af_method,
                           req_config=[["setup", ["channel width"]]])
    return af1, af2


@pytest.mark.filterwarnings(
    "ignore::dclab.rtdc_dataset.config.WrongConfigurationTypeWarning")
def test_af_0basic():
    ds = dclab.new_dataset(retrieve_data("fmt-hdf5_fl_2018.zip"))
    for cc in ["fl1_pos",
               "frame",
               "size_x",
               "size_y",
               "area_cvx",
               "circ",
               "image",
               "mask",
               "trace",
               "fl1_width",
               "pos_x",
               "pos_y",
               "fl1_area",
               "fl1_max",
               ]:
        assert cc in ds
        assert cc in ds.features_innate

    # ancillaries
    for cc in ["area_um",
               "contour",
               "time",
               "volume",
               ]:
        assert cc in ds
        assert cc not in ds.features_innate


def test_af_0error():
    keys = ["circ"]
    ddict = example_data_dict(size=8472, keys=keys)
    ds = dclab.new_dataset(ddict)
    try:
        ds["unknown_column"]
    except KeyError:
        pass
    else:
        raise ValueError("Should have raised KeyError!")


@pytest.mark.filterwarnings(
    "ignore::dclab.rtdc_dataset.config.WrongConfigurationTypeWarning")
def test_af_aspect():
    path = retrieve_data("fmt-hdf5_mask-contour_2018.zip")
    # Remove the innate feature to force computation.
    with h5py.File(path, "a") as h5:
        aspect_ref = h5["events"]["aspect"][:]
        del h5["events"]["aspect"]
    ds = dclab.new_dataset(path)
    assert "aspect" not in ds.features_innate, "sanity check"
    aspect = ds["aspect"]
    assert np.allclose(aspect, ds["size_x"] / ds["size_y"])
    assert np.allclose(aspect, aspect_ref)
    assert np.allclose(aspect[0], 2.625)


@pytest.mark.filterwarnings(
    "ignore::dclab.rtdc_dataset.config.WrongConfigurationTypeWarning")
def test_af_area_ratio():
    path = retrieve_data("fmt-hdf5_mask-contour_2018.zip")
    # Remove the innate feature to force computation.
    with h5py.File(path, "a") as h5:
        ratio_ref = h5["events"]["area_ratio"][:]
        del h5["events"]["area_ratio"]
    ds = dclab.new_dataset(path)
    assert "area_ratio" not in ds.features_innate, "sanity check"
    comp_ratio = ds["area_ratio"]
    # The convex area is always >= the raw area
    assert np.all(comp_ratio >= 1)
    assert np.allclose(comp_ratio, ratio_ref)
    assert np.allclose(comp_ratio[0], 2.1235955)


def test_af_deform():
    keys = ["circ"]
    ddict = example_data_dict(size=8472, keys=keys)
    ds = dclab.new_dataset(ddict)
    assert np.allclose(ds["deform"], 1 - ds["circ"])


@pytest.mark.filterwarnings(
    "ignore::dclab.rtdc_dataset.config.WrongConfigurationTypeWarning")
@pytest.mark.parametrize("path", [
    "fmt-hdf5_fl_2018.zip",
    "fmt-hdf5_mask-contour_2018.zip",
    "fmt-hdf5_image-bg_2020.zip",
    "fmt-hdf5_image-mask-blood_2021.zip",
    "fmt-hdf5_wide-channel_2023.zip",
])
def test_af_method_called_once_with_shared_pipeline(
        fake_af_cleanup_fixture, path):
    """Verifies that when an `AncillaryFeature.method` is shared between
    ancillary features, the `method` itself is only called once. All ancillary
    features that share the `method` will be populated in this single call.
    """
    af1, af2 = fake_af_cleanup_fixture
    ds = dclab.new_dataset(retrieve_data(path))
    assert af1.feature_name not in ds.features_innate
    assert af2.feature_name not in ds.features_innate
    assert af1.feature_name in ds
    assert af2.feature_name in ds

    feats = [af1.feature_name, af2.feature_name]

    assert shared_fake_af_method.calls == 0
    assert len(ds._ancillaries) == 0

    _ = ds[af1.feature_name]
    assert shared_fake_af_method.calls == 1
    assert len(ds._ancillaries) == 2
    assert all(k in ds._ancillaries for k in feats)

    _ = ds[af2.feature_name]
    assert shared_fake_af_method.calls == 1, "method is not called again"
    assert len(ds._ancillaries) == 2


@pytest.mark.filterwarnings(
    "ignore::dclab.rtdc_dataset.config.WrongConfigurationTypeWarning")
@pytest.mark.parametrize("path", [
    "fmt-hdf5_fl_2018.zip",
    "fmt-hdf5_mask-contour_2018.zip",
    "fmt-hdf5_image-bg_2020.zip",
    "fmt-hdf5_image-mask-blood_2021.zip",
    "fmt-hdf5_wide-channel_2023.zip",
])
def test_af_recomputed_on_hash_change(fake_af_cleanup_fixture, path):
    """Check whether features are recomputed when the hash changes"""
    af1, af2 = fake_af_cleanup_fixture
    ds = dclab.new_dataset(retrieve_data(path))
    assert af1.feature_name not in ds.features_innate
    assert af2.feature_name not in ds.features_innate
    assert af1.feature_name in ds
    assert af2.feature_name in ds

    ud1a = ds[af1.feature_name]
    ud2a = ds[af2.feature_name]

    ds.config["setup"]["channel width"] *= 1.1

    ud1b = ds[af1.feature_name]
    ud2b = ds[af2.feature_name]

    assert np.all(ud1a != ud1b)
    assert np.allclose(ud1a * 1.1, ud1b)
    assert np.all(ud2a != ud2b)
    assert np.allclose(ud2a * 1.1, ud2b)


@pytest.mark.filterwarnings(
    "ignore::dclab.rtdc_dataset.config.WrongConfigurationTypeWarning")
def test_af_time():
    ds = dclab.new_dataset(retrieve_data("fmt-hdf5_fl_2018.zip"))
    assert "time" not in ds.features_innate, "sanity check"
    time = ds["time"]
    frame = ds["frame"]
    fr = ds.config["imaging"]["frame rate"]
    assert np.allclose(time, frame / fr, atol=0, rtol=1e-7)
    assert np.allclose(time[1], 0.335625, atol=0, rtol=1e-7)
    assert np.all(np.diff(time) > 0)


@pytest.mark.filterwarnings(
    "ignore::dclab.rtdc_dataset.config.WrongConfigurationTypeWarning")
def test_af_warning_from_check_data_size():
    h5path = retrieve_data("fmt-hdf5_fl_2018.zip")
    with dclab.new_dataset(h5path) as ds:
        data = np.arange(len(ds)//2)
        data_dict = {"name1": data}
        with pytest.warns(BadFeatureSizeWarning):
            AncillaryFeature.check_data_size(ds, data_dict)


def test_af_feature_property_core():
    ddict = example_data_dict(size=67, keys=["area_um", "circ"])
    ds = dclab.new_dataset(ddict)
    assert "deform" in ds.features_ancillary
    assert ds.features_ancillary == ["deform", "index"]
    assert ds.features == ["area_um", "circ", "deform", "index"]
    # trigger computation of deformation
    assert np.allclose(ds["circ"], 1 - ds["deform"])
    # check again
    assert ds.features_ancillary == ["deform", "index"]


def test_af_feature_property_core_control():
    # Here, deformation is already an innate feature
    ddict = example_data_dict(size=67, keys=["area_um", "circ", "deform"])
    ds = dclab.new_dataset(ddict)
    assert "deform" not in ds.features_ancillary
    assert ds.features_ancillary == ["index"]
    assert ds.features == ["area_um", "circ", "deform", "index"]
