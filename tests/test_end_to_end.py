"""End-to-end CLI run on fresh data plus malformed-input stress."""
import csv
import json
import math

from bondengine.cli import main


def test_demo_pipeline(tmp_path):
    d, o = tmp_path / "data", tmp_path / "out"
    main(["generate", "--out", str(d), "--n", "300", "--seed", "11"])
    main(["price", "--data", str(d), "--out", str(o)])
    s = json.loads((o / "summary.json").read_text())
    assert s["bonds_priced"] == 300 and s["curve_pillars"] == 9
    rows = list(csv.DictReader(open(o / "prices.csv")))
    for r in rows:
        assert all(math.isfinite(float(r[k])) for k in ("clean", "dirty", "ytm", "modified_duration"))
        assert float(r["dirty"]) > 0
    # same inputs -> byte-identical output
    main(["price", "--data", str(d), "--out", str(tmp_path / "out2")])
    assert (o / "prices.csv").read_bytes() == (tmp_path / "out2" / "prices.csv").read_bytes()


def test_malformed_rows_are_reported_not_fatal(tmp_path):
    d, o = tmp_path / "data", tmp_path / "out"
    main(["generate", "--out", str(d), "--n", "20", "--seed", "1"])
    with open(d / "bonds.csv", "a") as fh:
        fh.write("BAD1,2020-01-01,2019-01-01,0.05,2,ACT/360,100,100,MF,0,0,\n")
        fh.write("BAD2,2020-01-01,2030-01-01,0.05,3,ACT/360,100,100,MF,0,0,\n")
        fh.write("BAD3,2020-01-01,2030-01-01,0.05,2,BUS/252,100,100,MF,0,0,\n")
        fh.write("B000000,2020-01-01,2030-01-01,0.05,2,ACT/360,100,100,MF,0,0,\n")
    with open(d / "market.csv", "a") as fh:
        fh.write("B000001,CLEAN,-50\nB000002,PRICE,99\nB000003,YIELD,nan\n")
    main(["price", "--data", str(d), "--out", str(o)])
    errs = {r["bond_id"]: r["error"] for r in csv.DictReader(open(o / "errors.csv"))}
    for k in ("BAD1", "BAD2", "BAD3", "B000001", "B000002", "B000003"):
        assert k in errs
    assert "duplicate" in errs["B000000"]
    priced = {r["bond_id"] for r in csv.DictReader(open(o / "prices.csv"))}
    assert not priced & set(errs) - {"B000000"}
