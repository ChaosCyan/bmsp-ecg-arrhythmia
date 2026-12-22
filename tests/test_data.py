from bmsp_ecg.data import (
    AAMI_SYMBOLS,
    DS1_RECORDS,
    DS2_RECORDS,
    EXCLUDED_RECORDS,
    FINE_TO_TARGET,
    SYMBOL_TO_CLASS,
    TARGET_CLASSES,
    validate_protocol,
)


def test_protocol_is_disjoint_and_complete():
    validate_protocol()
    ds1, ds2, excluded = set(DS1_RECORDS), set(DS2_RECORDS), set(EXCLUDED_RECORDS)
    assert len(ds1) == 23 and len(ds2) == 21 and len(excluded) == 4
    assert ds1.isdisjoint(ds2) and not ((ds1 | ds2) & excluded)
    assert len(ds1 | ds2 | excluded) == 48
    # Records 201 and 202 are from the same subject in MIT-BIH: keep them together.
    assert ("201" in ds1) and ("202" in ds1)
    assert not ({"201", "202"} & ds2)


def test_aami_symbol_mapping_complete():
    expected = {
        "N": {"N", "L", "R", "e", "j"},
        "S": {"A", "a", "J", "S"},
        "V": {"V", "E"},
        "F": {"F"},
        "Q": {"/", "f", "Q"},
    }
    for cls, symbols in expected.items():
        assert set(AAMI_SYMBOLS[cls]) == symbols
    assert len(SYMBOL_TO_CLASS) == sum(len(v) for v in expected.values())


def test_primary_target_merges_only_fusion_into_ventricular():
    assert TARGET_CLASSES == ("N", "S", "V")
    assert FINE_TO_TARGET == {"N": "N", "S": "S", "V": "V", "F": "V"}

