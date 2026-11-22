from app.data_engine.semantic import name_hint, name_tokens


def test_tokens_split_all_styles():
    assert name_tokens("customer_id") == ["customer", "id"]
    assert name_tokens("customerID") == ["customer", "id"]
    assert name_tokens("Customer ID") == ["customer", "id"]
    assert name_tokens("joiningDate") == ["joining", "date"]


def test_identifier_hint():
    h = name_hint("customer_id")
    assert h["semantic_type"] == "identifier"
    assert h["confidence"] == 0.6


def test_hint_is_case_insensitive():
    assert name_hint("EMAIL")["semantic_type"] == "email"
    assert name_hint("Age")["semantic_type"] == "age"


def test_camel_case_date():
    assert name_hint("joiningDate")["semantic_type"] == "date"


def test_ambiguous_name_has_lower_confidence():
    h = name_hint("city_name")
    assert h["semantic_type"] == "geographic"
    assert h["confidence"] == 0.4
    assert "person_name" in h["reason"]


def test_person_name_alone():
    assert name_hint("first_name")["semantic_type"] == "person_name"


def test_no_hint_for_unknown_name():
    assert name_hint("x1") is None