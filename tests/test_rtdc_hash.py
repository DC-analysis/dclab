import pytest

from dclab import new_dataset


from helper_methods import example_data_dict, retrieve_data


def test_hash_dict():
    ddict = example_data_dict()
    ds = new_dataset(ddict)
    assert ds.hash == "5f75fb72c849471c136b2f93c118c4fb"


@pytest.mark.filterwarnings(
    "ignore::dclab.rtdc_dataset.config.WrongConfigurationTypeWarning")
def test_hash_hierarchy():
    ds1 = new_dataset(retrieve_data("fmt-hdf5_fl_2018.zip"))
    ds2 = new_dataset(ds1)
    assert ds1.hash == "4ec141f7f86b4887f8437e4c50e0cc54"
    assert ds2.hash == "ecb9bddfff9b2abc28e94bfefdc79f00"


@pytest.mark.filterwarnings(
    "ignore::dclab.rtdc_dataset.config.WrongConfigurationTypeWarning")
def test_hash_tdms():
    pytest.importorskip("nptdms")
    tdms_path = retrieve_data("fmt-tdms_fl-image_2016.zip")
    ds = new_dataset(tdms_path)
    assert ds.hash == "92601489292dc9bf9fc040f87d9169c0"


if __name__ == "__main__":
    # Run all tests
    loc = locals()
    for key in list(loc.keys()):
        if key.startswith("test_") and callable(loc[key]):
            loc[key]()
