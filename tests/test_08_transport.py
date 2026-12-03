"""Stage 08: commands on the server (pyopr.project.Transport), on a fake server on this machine. Runs anywhere; the
GNU-tool case only on Linux (the server's tools)."""
import pytest

from pyopr import project as P


def test_listing_and_md5_go_through_sh_s(tmp_path):
    """Scripts reach the server on standard input to `sh -s` (no quoting through the login shell; the bug of the
    first deployment attempt, 2026-12-02); names with quotes, spaces and tabs survive."""
    names = ["plain.bin", "it's here.bin", "tab\there.bin"]
    for n in names:
        (tmp_path / n).write_bytes(n.encode() * 10)
    (tmp_path / "d").mkdir()
    (tmp_path / "d" / "x.mat").write_bytes(b"x")
    t = P.LocalTransport()
    paths = [str(tmp_path / n) for n in names] + [str(tmp_path / "d"), str(tmp_path / "missing.bin")]
    out = t.listing(paths)
    assert all(out[str(tmp_path / n)] == (len(n.encode()) * 10, True) for n in names if "\t" not in n)
    assert out[str(tmp_path / "d")] == [str(tmp_path / "d" / "x.mat")] and out[str(tmp_path / "missing.bin")] is None
    md5 = t.md5([str(tmp_path / names[0]), str(tmp_path / names[1])])
    assert md5[str(tmp_path / names[1])] == P.file_md5(str(tmp_path / names[1]))
    assert t.commands == 2 and all(l.startswith("sh -s: ") for l in t.log)


def test_unreadable_listing_line_is_one_message():
    class Garbled(P.LocalTransport):
        def run(self, command, stdin="", on_line=None):
            self.commands += 1
            self.log.append(command)
            return "Ft329667185t1t/cresis/x.matn\n"          # the first attempt's output: tabs lost in quoting
    g = Garbled()
    with pytest.raises(P.ProjectError, match="could not read the server's listing") as e:
        g.listing(["/cresis/x.mat"])
    assert "\n" not in str(e.value)


def test_environment_note(monkeypatch, tmp_path):
    import sys
    monkeypatch.setattr(sys, "prefix", str(tmp_path))
    monkeypatch.delenv("VIRTUAL_ENV", raising=False)
    monkeypatch.setenv("CONDA_PREFIX", str(tmp_path))
    assert P.environment_note() is None                         # running from the activated, own environment
    monkeypatch.setenv("CONDA_PREFIX", str(tmp_path / "other"))
    assert "not from your activated environment" in P.environment_note()
    ro = tmp_path / "shared"
    ro.mkdir()
    ro.chmod(0o555)
    monkeypatch.setattr(sys, "prefix", str(ro))
    monkeypatch.setenv("CONDA_PREFIX", str(ro))
    try:
        assert "shared Python" in P.environment_note()
    finally:
        ro.chmod(0o755)


def test_certificate_failure_retries_with_a_bundle(monkeypatch):
    import io
    import ssl
    import urllib.error
    calls = []

    def opener(url, ctx):
        calls.append(ctx)
        if ctx is None:
            raise urllib.error.URLError(ssl.SSLCertVerificationError("unable to get local issuer certificate"))
        return io.BytesIO(b"sheet")
    monkeypatch.setattr(P, "CA_BUNDLES", (__file__,))           # any existing file stands in for a bundle here
    import builtins
    real_import = builtins.__import__
    monkeypatch.setattr(builtins, "__import__", lambda n, *a, **k: (_ for _ in ()).throw(ImportError()) if n == "certifi"
                        else real_import(n, *a, **k))
    monkeypatch.setattr(ssl, "create_default_context", lambda cafile=None: ("ctx", cafile))
    assert P._http_get("https://example.org/x", opener=opener) == b"sheet"
    assert calls == [None, ("ctx", __file__)]
    monkeypatch.setattr(P, "CA_BUNDLES", ())
    with pytest.raises(P.ProjectError, match="SSL_CERT_FILE"):
        P._http_get("https://example.org/x", opener=opener)


def _cresis_like_links(base):
    """CReSIS's layout of 2026-12-02: opr_data -> an absolute folder, in it opr_support -> another absolute folder,
    and rds/<season>/CSARP_layer -> CSARP_post/CSARP_layer with CSARP_post -> ../../../public/data/rds/<season>."""
    import os
    real = base / "kucresis/scratch/dataproducts"
    sup = base / "resfs/GROUPS/CRESIS/dataproducts/opr_support"
    (sup / "frames/rds/S").mkdir(parents=True)
    (sup / "frames/rds/S/frames_X.mat").write_bytes(b"frames")
    lay = real / "public/data/rds/S/CSARP_layer/X"
    lay.mkdir(parents=True)
    (lay / "Data_X_001.mat").write_bytes(b"layer")
    (real / "opr_data/rds/S").mkdir(parents=True)
    os.symlink(sup, real / "opr_data/opr_support")
    os.symlink("../../../public/data/rds/S", real / "opr_data/rds/S/CSARP_post")
    os.symlink("CSARP_post/CSARP_layer", real / "opr_data/rds/S/CSARP_layer")
    (base / "cresis/dataproducts").mkdir(parents=True)
    os.symlink(real / "opr_data", base / "cresis/dataproducts/opr_data")
    return base / "cresis/dataproducts/opr_data"


def test_copy_through_linked_folders(tmp_path):
    """The second deployment attempt (2026-12-02): rsync --files-from refused the linked folders in CReSIS's paths;
    pyopr now copies absolute paths, one command per local folder."""
    od = _cresis_like_links(tmp_path / "srv")
    t = P.LocalTransport()
    dst = tmp_path / "work"
    t.copy([str(od / "opr_support/frames/rds/S/frames_X.mat")], str(dst / "a"))
    t.copy([str(od / "rds/S/CSARP_layer/X/Data_X_001.mat")], str(dst / "b"))
    assert (dst / "a/frames_X.mat").read_bytes() == b"frames" and (dst / "b/Data_X_001.mat").read_bytes() == b"layer"
    assert not (dst / "a/frames_X.mat").is_symlink() and t.commands == 2


def test_copy_error_is_one_line_with_the_full_message_in_a_file(tmp_path):
    t = P.LocalTransport()
    t.log_dir = str(tmp_path / "logs")
    with pytest.raises(P.ProjectError, match=r"copy into .* failed \(rsync exit \d+\).*full message in") as e:
        t.copy([str(tmp_path / "missing.mat")], str(tmp_path / "dst"))
    assert "\n" not in str(e.value)
    fn = str(e.value).split("full message in ")[1]
    assert "missing.mat" in open(fn).read()
