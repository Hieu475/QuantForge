"""quantforge.tools.dashboard: the page builds from whatever this machine has, without torch or a GPU."""
import json
import re
import threading
import urllib.error
import urllib.request

from quantforge.tools import dashboard


def _embedded(page: str) -> dict:
    m = re.search(r"<script>window\.QF=(.*?);</script>", page, re.S)
    assert m, "the page does not carry its data"
    return json.loads(m.group(1).replace("<\\/", "</"))


def test_collect_and_render(tmp_path):
    data = dashboard.collect()
    for section in ("environment", "compiler", "optimizer", "runtime", "profiler"):
        assert section in data and "error" not in data[section], data.get(section)
    page = dashboard.render(data)
    assert page.startswith("<!DOCTYPE html>") and 'data-live="0"' in page
    back = _embedded(page)
    assert back["environment"]["quantforge"] == data["environment"]["quantforge"]
    # every torch op the C++ runtime declares is listed
    assert any(s.startswith("w4a16_gemm(") for s in data["runtime"]["ops"])
    out = tmp_path / "page.html"
    assert dashboard.main(["-o", str(out)]) == 0
    assert "window.QF=" in out.read_text(encoding="utf-8")


def test_data_cannot_close_the_script_tag():
    page = dashboard.render({"built": 0, "environment": {"quantforge": "</script><b>x"}})
    assert "</script><b>x" not in page and _embedded(page)["environment"]["quantforge"] == "</script><b>x"


def test_plan_cache_keys_are_parsed(tmp_path, monkeypatch):
    cache = tmp_path / "tune.json"
    cache.write_text(json.dumps({
        "tile1|NVIDIA_GeForce_RTX_4050_Laptop_GPU|r128|K1536|N1536": "block-tile-m=64",
        "atomic1|NVIDIA_GeForce_RTX_4050_Laptop_GPU|g128|K11008|N2048": "",
        "NVIDIA GeForce RTX 4050 Laptop GPU|w4|g128|f32|M128|K4096|N4096": {"opts": "block-tile-k=64", "tried": 7, "us": 150.8},
    }))
    monkeypatch.setenv("QUANTFORGE_TUNE_CACHE", str(cache))
    o = dashboard.collect_optimizer()
    by = {e["planner"]: e for e in o["entries"]}
    assert by["tile_plan"]["M"] == 128 and by["tile_plan"]["K"] == 1536 and by["tile_plan"]["decision"] == "block-tile-m=64"
    assert by["atomic_plan"]["decision"] == "(default)"
    assert by["autotune"]["us"] == 150.8 and by["autotune"]["gpu"] == "NVIDIA GeForce RTX 4050 Laptop GPU"


def test_bad_plan_cache_does_not_break_the_page(tmp_path, monkeypatch):
    cache = tmp_path / "tune.json"
    cache.write_text("{not json")
    monkeypatch.setenv("QUANTFORGE_TUNE_CACHE", str(cache))
    o = dashboard.collect_optimizer()
    assert "error" in o and o["entries"] == []


def test_profiler_reads_op_timings_with_marlin():
    p = dashboard.collect_profiler()
    for ds in p["ops"].values():
        for r in ds["rows"]:
            assert r["K"] > 0 and r["N"] > 0 and r["M"] > 0 and r["us"]["Marlin"] > 0


def test_server_routes():
    srv = dashboard.make_server("127.0.0.1", 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        page = urllib.request.urlopen(base + "/", timeout=60).read().decode()
        assert 'data-live="1"' in page
        assert isinstance(json.loads(urllib.request.urlopen(base + "/api/gpu", timeout=30).read()), list)
        assert isinstance(json.loads(urllib.request.urlopen(base + "/api/gpu/history", timeout=30).read()), list)
        assert "compiler" in json.loads(urllib.request.urlopen(base + "/api/data", timeout=60).read())
        try:
            urllib.request.urlopen(base + "/nope", timeout=10)
            raise AssertionError("expected 404")
        except urllib.error.HTTPError as e:
            assert e.code == 404
    finally:
        srv.shutdown()


def test_recommendations_from_data():
    d = {"environment": {"power": {"platform_profile": "balanced", "cpu_governor": "performance", "on_ac": True}},
         "compiler": {"kernel_cache": {"bytes": 3 << 30, "kernels": 5000, "dir": "/x"}},
         "optimizer": {}, "runtime": {"packs": [], "knobs": [{"name": "QUANTFORGE_BIR", "value": None}], "extensions": []},
         "profiler": {"ops": {"baselines/a_rtx4050": {"gpu": "RTX 4050", "mtime": 1, "rows": [
             {"K": 4096, "N": 4096, "M": 64, "us": {"QuantForge": 90.0, "Marlin": 60.0}, "src": "a.json"},
             {"K": 4096, "N": 4096, "M": 1, "us": {"QuantForge": 20.0, "Marlin": 21.0}, "src": "a.json"}]}},
             "vllm": [{"set": "rtx3090_sm86/final", "backend": "gptq_marlin", "points": {"64": 1000.0}, "file": "m", "gpu": "RTX 3090"},
                      {"set": "rtx3090_sm86/final", "backend": "quantforge_w4a8", "points": {"64": 1300.0}, "file": "w", "gpu": "RTX 3090"}]}}
    recs = dashboard.recommendations(d)
    ids = [r["id"] for r in recs]
    assert ids[0].startswith("gap-") and recs[0]["severity"] == "high" and "64 rows 4096x4096: 0.67x" in recs[0]["evidence"][0]
    assert not any(r["id"] == "gap-baselines/a_rtx4050-1" for r in recs)    # decode is on par
    assert {"power-state", "kernel-cache", "bir-off", "no-pack", "w4a8-RTX 3090"} <= set(ids)
    sev = [r["severity"] for r in recs]
    assert sev == sorted(sev, key=["high", "medium", "low", "info"].index)
