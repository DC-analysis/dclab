import pathlib
import typing

import h5py
import numpy as np
import pytest

import dclab
from dclab import new_dataset
from dclab.features.contour import (
    get_contour, get_contour_lazily, NoValidContourFoundError
)
from dclab.features.volume import get_volume

from scipy.ndimage import binary_fill_holes

from helper_methods import retrieve_data


@pytest.mark.filterwarnings(
    "ignore::dclab.rtdc_dataset.config.WrongConfigurationTypeWarning")
def test_af_contour_basic():
    ds1 = dclab.new_dataset(retrieve_data("fmt-hdf5_mask-contour_2018.zip"))
    # export all data except for contour data
    features = ds1.features
    features.remove("contour")
    dspath = pathlib.Path(ds1.path)
    tempout = dspath.parent / (dspath.name + "without_contour.rtdc")
    ds1.export.hdf5(tempout, features=features)
    ds2 = dclab.new_dataset(tempout)

    for ii in range(len(ds1)):
        cin = ds1["contour"][ii]
        cout = ds2["contour"][ii]
        # simple presence test
        for ci in cin:
            assert ci in cout
        # order
        for jj in range(1, len(cin)):
            c2 = np.roll(cin, jj, axis=0)
            if np.all(c2 == cout):
                break
        else:
            assert False, "contours not matching, check orientation?"


@pytest.mark.filterwarnings(
    "ignore::dclab.rtdc_dataset.config.WrongConfigurationTypeWarning")
def test_artefact():
    ds = new_dataset(retrieve_data("fmt-hdf5_fl-no-contour_2019.zip"))
    # This would raise a "dclab.features.contour.NoValidContourFoundError:
    # Event 1, No contour found!" in dclab version <= 0.22.1
    cont = ds["contour"][1]
    assert len(cont) == 37, "just to be sure there really is something"


def test_empty_mask():
    mask = np.zeros((20, 30), dtype=bool)
    with pytest.raises(NoValidContourFoundError, match="No contour found"):
        get_contour(mask)

    masks = np.zeros((3, 20, 30), dtype=bool)
    masks[0, 5:10, 5:10] = True
    masks[2, 5:10, 5:10] = True
    cont = get_contour_lazily(masks)
    assert len(cont[0])
    with pytest.raises(NoValidContourFoundError,
                       match="Event 1, No contour found"):
        cont[1]
    assert len(cont[2])


@pytest.mark.filterwarnings(
    "ignore::dclab.rtdc_dataset.config.WrongConfigurationTypeWarning")
def test_lazy_contour_basic():
    ds = new_dataset(retrieve_data("fmt-hdf5_mask-contour_2018.zip"))
    masks = ds["mask"][:]
    cont1 = get_contour_lazily(masks)
    cont2 = get_contour(masks)
    for ii in range(len(ds)):
        assert np.all(cont1[ii] == cont2[ii])


@pytest.mark.filterwarnings(
    "ignore::dclab.rtdc_dataset.config.WrongConfigurationTypeWarning")
@pytest.mark.parametrize("idxs",
                         [slice(0, 5, 2),
                          [0, 2, 4],
                          np.array([0, 2, 4]),
                          np.array([True, False, True, False, True,
                                    False, False, False])
                          ])
def test_lazy_contour_slicing(idxs):
    h5path = retrieve_data("fmt-hdf5_mask-contour_2018.zip")

    contours_ref = []
    with h5py.File(h5path, "a") as h5:
        indices = np.arange(len(h5["events"]["deform"]))[idxs]
        assert np.all(indices == [0, 2, 4])
        for idn in indices:
            contours_ref.append(h5["events"]["contour"][str(idn)][:])
        del h5["events"]["contour"]
        masks_ref = np.array(h5["events"]["mask"][:][idxs], dtype=bool)

    with new_dataset(h5path) as ds:
        # sanity check
        assert "contour" not in ds.features_innate
        contours_test = ds["contour"][idxs]

    for csoll, cist, mask in zip(contours_ref, contours_test, masks_ref):
        # we cannot compare the contours directly, because they may
        # have different starting points. So we compare the masks.
        mask_ist = np.zeros_like(mask)
        mask_ist[cist[:, 1], cist[:, 0]] = True
        mask_ist = binary_fill_holes(mask_ist)

        assert np.all(mask_ist == mask)
        # remove them so we don't make any mistakes in defining
        # the next mask.
        del cist
        del mask_ist

        mask_soll = np.zeros_like(mask)
        mask_soll[csoll[:, 1], csoll[:, 0]] = True
        mask_soll = binary_fill_holes(mask_soll)
        assert np.all(mask_soll == mask)


@pytest.mark.filterwarnings(
    "ignore::dclab.rtdc_dataset.config.WrongConfigurationTypeWarning")
def test_lazy_contour_single():
    ds = new_dataset(retrieve_data("fmt-hdf5_mask-contour_2018.zip"))
    masks = ds["mask"][:]
    c_all = get_contour_lazily(masks)
    c_0 = get_contour_lazily(masks[0])
    c_1 = get_contour_lazily(masks[1])
    assert np.all(c_0 == c_all[0])
    assert np.all(c_1 == c_all[1])
    assert len(c_0) != len(c_all[1])


@pytest.mark.filterwarnings(
    "ignore::dclab.rtdc_dataset.config.WrongConfigurationTypeWarning")
def test_lazy_contour_timing(monkeypatch):
    """Contours must only be computed when they are accessed

    This test used to compare execution times, which was flaky.
    Count the number of contour computations instead.
    """
    ds = new_dataset(retrieve_data("fmt-hdf5_mask-contour_2018.zip"))
    masks = ds["mask"][:]
    find_contours = dclab.features.contour.find_contours
    num_computed = []

    def find_contours_counted(*args, **kwargs):
        num_computed.append(1)
        return find_contours(*args, **kwargs)

    monkeypatch.setattr(dclab.features.contour, "find_contours",
                        find_contours_counted)

    conts = get_contour_lazily(masks)
    assert len(conts) == len(masks)
    assert len(num_computed) == 0
    # access a single contour
    assert np.all(conts[1] == get_contour(masks[1]))
    assert len(num_computed) == 2
    # the contour is cached
    assert np.all(conts[1] == get_contour(masks[1]))
    assert len(num_computed) == 3
    # computing all contours
    get_contour(masks)
    assert len(num_computed) == 3 + len(masks)


@pytest.mark.filterwarnings(
    "ignore::dclab.rtdc_dataset.config.WrongConfigurationTypeWarning")
def test_lazy_contour_type():
    ds1 = new_dataset(retrieve_data("fmt-hdf5_mask-contour_2018.zip"))
    c1 = ds1["contour"]
    # force computation of contour data
    ds1._events._features.remove("contour")
    c2 = ds1["contour"]
    assert isinstance(c1, dclab.rtdc_dataset.fmt_hdf5.H5ContourEvent)
    assert isinstance(c2, dclab.features.contour.LazyContourList)


@pytest.mark.filterwarnings(
    "ignore::dclab.rtdc_dataset.config.WrongConfigurationTypeWarning")
def test_simple_contour():
    ds = new_dataset(retrieve_data("fmt-hdf5_mask-contour_2018.zip"))
    cin = ds["contour"][2]
    mask = np.zeros_like(ds["image"][2], dtype="bool")
    mask[cin[:, 1], cin[:, 0]] = True
    cout = get_contour(mask)
    # length
    assert len(cin) == len(cout)
    # simple presence test
    for ci in cin:
        assert ci in cout
    # order
    for ii in range(1, len(cin)):
        c2 = np.roll(cin, ii, axis=0)
        if np.all(c2 == cout):
            break
    else:
        assert False, "contours not matching, check orientation?"


@pytest.mark.filterwarnings(
    "ignore::dclab.rtdc_dataset.config.WrongConfigurationTypeWarning")
def test_volume():
    ds = new_dataset(retrieve_data("fmt-hdf5_mask-contour_2018.zip"))
    mask = [mi for mi in ds["mask"]]
    cont1 = [ci for ci in ds["contour"]]
    cont2 = get_contour(mask)

    kw = {"pos_x": ds["pos_x"],
          "pos_y": ds["pos_y"],
          "pix": ds.config["imaging"]["pixel size"]}

    v1 = get_volume(cont=cont1, **kw)
    v2 = get_volume(cont=cont2, **kw)

    assert np.allclose(v1, v2)


@pytest.mark.parametrize("func", [get_contour, get_contour_lazily])
def test_type_hints(func):
    """Type hints must be resolvable (`np.int` does not exist anymore)"""
    hints = typing.get_type_hints(func)
    assert "mask" in hints
