import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from vllm_rlt.core.pd_receipt import ReceiptAuthority, confirm_receipt, receipt_key


@pytest.fixture
def issuer(tmp_path):
    epoch = [1]
    authority = ReceiptAuthority(tmp_path, lambda: epoch[0])
    try:
        yield authority, epoch, tmp_path
    finally:
        authority.close()


def proof(ticket, generation):
    return receipt_key(
        ticket, "history", {"transfer": {"remote_registration_generation": generation}}
    )


def test_live_generation_and_republication(issuer):
    authority, epoch, root = issuer
    old = proof("first", 1)
    authority.publish("req1", old, 1)
    assert not confirm_receipt(root, proof("first", 2), claim=True)
    assert not confirm_receipt(root, proof("different-ticket", 1), claim=True)
    assert confirm_receipt(root, old, claim=True)
    assert not confirm_receipt(root, old, claim=True)
    assert confirm_receipt(root, old, claim=False)
    epoch[0] = 2
    assert not confirm_receipt(root, old, claim=False)
    with pytest.raises(ValueError, match="registration"):
        authority.publish("stale", proof("stale", 1), 1)
    new = proof("second", 2)
    authority.publish("req2", new, 2)
    assert confirm_receipt(root, new, claim=True)
    authority.retire("req1")
    authority.retire("req2")
    assert not confirm_receipt(root, new, claim=False)
    assert not authority.live and not authority.by_request


def test_two_claims_one_owner(issuer):
    authority, _, root = issuer
    key = proof("ticket", 1)
    authority.publish("p", key, 1)
    barrier = threading.Barrier(2)

    def claim():
        barrier.wait()
        return confirm_receipt(root, key, claim=True)

    with ThreadPoolExecutor(2) as pool:
        futures = [pool.submit(claim) for _ in range(2)]
        assert sorted(f.result() for f in futures) == [False, True]
    authority.retire("p")
    assert not confirm_receipt(root, key, claim=True)


def test_producer_shutdown_invalidates_unused_proof(tmp_path):
    authority = ReceiptAuthority(tmp_path, lambda: 1)
    key = proof("gone", 1)
    authority.publish("p", key, 1)
    authority.close()
    assert not confirm_receipt(tmp_path, key, claim=True)
    restarted = ReceiptAuthority(tmp_path, lambda: 1)
    try:
        assert not confirm_receipt(tmp_path, key, claim=True)
    finally:
        restarted.close()
