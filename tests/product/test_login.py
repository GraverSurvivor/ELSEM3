"""The Studio's login (src/product/login.py)."""

from src.product.login import describe, for_launch, login_check


def test_no_login_set_up_means_none_and_a_warning_when_shared():
    assert login_check({}) is None
    assert "WARNING" in describe(None, share=True) and "WARNING" not in describe(None, share=False)


def test_one_shared_password_any_name():
    check = login_check({"FAIRGATE_PASSWORD": "s3cret"})
    assert check("asha", "s3cret") and check("Ravi", "s3cret")
    assert not check("asha", "wrong") and not check("", "s3cret") and not check("asha", "")
    assert "s3cret" not in describe(check, share=True)


def test_one_login_per_person():
    check = login_check({"FAIRGATE_USERS": "asha:one, ravi:two:with-colon", "FAIRGATE_PASSWORD": "ignored"})
    assert check("asha", "one") and check("ASHA ", "one") and check("ravi", "two:with-colon")
    assert not check("asha", "two:with-colon") and not check("nobody", "one") and not check("asha", "ignored")


def test_a_public_link_always_gets_a_login():
    check, line = for_launch(share=True, environ={})
    password = line.split("the password:")[1].split()[0]
    assert check("anyone", password) and not check("anyone", "guess")
    check, line = for_launch(share=True, environ={"FAIRGATE_PASSWORD": "mine"})
    assert check("a", "mine") and "mine" not in line
    assert for_launch(share=False, environ={})[0] is None  # this computer only: no login needed
