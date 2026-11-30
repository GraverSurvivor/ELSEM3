"""The Studio's login (src/product/login.py)."""

from src.product.login import MAX_TRIES_PER_NAME, describe, for_launch, login_check


def test_no_login_set_up_means_none_and_a_warning_when_shared():
    assert login_check({}) is None
    assert "WARNING" in describe(None, share=True, environ={}) and "WARNING" not in describe(None, share=False, environ={})


def test_the_username_matters_too():
    check = login_check({"FAIRGATE_PASSWORD": "s3cret-pass"}, delay=0)
    assert check("fairgate", "s3cret-pass") and check(" FairGate ", "s3cret-pass")
    assert not check("asha", "s3cret-pass") and not check("", "s3cret-pass") and not check("fairgate", "wrong")
    own = login_check({"FAIRGATE_PASSWORD": "s3cret-pass", "FAIRGATE_USERNAME": "dhruv"}, delay=0)
    assert own("dhruv", "s3cret-pass") and not own("fairgate", "s3cret-pass")
    line = describe(own, share=True, environ={"FAIRGATE_PASSWORD": "s3cret-pass", "FAIRGATE_USERNAME": "dhruv"})
    assert "dhruv" in line and "s3cret" not in line


def test_one_login_per_person():
    check = login_check({"FAIRGATE_USERS": "asha:one, ravi:two:with-colon", "FAIRGATE_PASSWORD": "ignored"}, delay=0)
    assert check("asha", "one") and check("ASHA ", "one") and check("ravi", "two:with-colon")
    assert not check("asha", "two:with-colon") and not check("nobody", "one") and not check("asha", "ignored")


def test_too_many_wrong_tries_lock_the_name_out_for_a_while():
    now = [0.0]
    check = login_check({"FAIRGATE_PASSWORD": "right-pass"}, delay=0, clock=lambda: now[0])
    for _ in range(MAX_TRIES_PER_NAME):
        assert not check("fairgate", "guess")
    assert not check("fairgate", "right-pass")  # locked out, even with the right password
    now[0] += 301
    assert check("fairgate", "right-pass")


def test_a_public_link_always_gets_a_login():
    check, line = for_launch(share=True, environ={})
    password = line.split("password:")[1].split()[0]
    assert "username: fairgate" in line and check("fairgate", password)
    check, line = for_launch(share=True, environ={"FAIRGATE_PASSWORD": "mine-long-pass"})
    assert "mine-long-pass" not in line
    assert for_launch(share=False, environ={})[0] is None


def test_every_opening_asks_again_but_only_this_browser_is_signed_out():
    from src.product.login import LOGIN_EACH_VISIT_HEAD as head

    assert head.startswith("<script>") and "sessionStorage" in head
    assert "/logout?all_session=false" in head  # never signs out the other people logged in
    assert '"reload"' in head  # the reload Gradio does after a login is let through (no loop)
