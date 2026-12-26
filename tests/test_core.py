import io, pytest
from src import core
CSV="Timestamp,Sales Count,Redemption Count\n2025-07-05T10:15:00,3,1\n2025-07-05T10:30:00,4,2\n2025-07-05T10:30:00,4,2\n2025-07-05T11:15:00,9,9\n2025-07-05T11:30:00,-1,0\n"
def test_pipeline():
    d=core.load(io.StringIO(CSV))
    assert len(d)==3 and list(d.total)==[4,6,18] and d.pressure.iloc[0]==.25
    assert list(core.runs(d,d.total>0,2).intervals)==[2]
    assert core.kpis(d,18,4)["Weekend activity %"]==100
def test_bad_columns():
    with pytest.raises(ValueError): core.load(io.StringIO("a,b\n1,2\n"))
