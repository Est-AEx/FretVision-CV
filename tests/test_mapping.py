
from fretvision.tablature.mapping import candidate_positions
from fretvision.tablature.render import Tablature

def test_open_low_e():
    assert (0, 0) in candidate_positions(40, [40,45,50,55,59,64])

def test_tab():
    tab = Tablature()
    tab.add(0, 3)
    assert "e|3" in tab.render()
