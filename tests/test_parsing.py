from mdvc.parsing import parse_caption, parse_find, strip_thinking

RAW = """<think>
</think>
Scene: A kitchen with a wooden counter.
Events:
<0.0 - 4.5> A person slices an onion.
<4.5s - 9.0s> They put it in a pan.
- <9 - 12 seconds> Stirring.
<12.0 - 10.0> backwards span is dropped
<13.0 - 14.0>
01:10 - 01:20 mm:ss is not parsed
[15.0 - 16.0] bracket style
"""


def test_strip_thinking():
    assert strip_thinking("<think>\nfoo\n</think>\nbar") == "bar"
    assert strip_thinking("<think>bar") == "bar"


def test_parse_caption():
    scene, events, dropped, n = parse_caption(RAW)
    assert scene == "A kitchen with a wooden counter."
    assert [(e.start, e.end) for e in events] == [(0.0, 4.5), (4.5, 9.0), (9.0, 12.0)]
    assert events[2].text == "Stirring."
    assert len(dropped) == 4  # backwards, empty text, mm:ss, [a - b]


def test_scene_without_header():
    scene, events, _, _ = parse_caption("A dark room.\n<1 - 2> a door opens")
    assert scene == "A dark room." and len(events) == 1


def test_parse_find():
    assert parse_find("From 3.5 to 7.0.") == ((3.5, 7.0), True)
    assert parse_find("<think></think>The event happens from 3 seconds to 7 seconds.") == ((3.0, 7.0), True)
    assert parse_find("no idea") == (None, False)
    assert parse_find("From 9 to 2.") == ((2.0, 9.0), False)
