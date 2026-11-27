from training.convert_dementiabank import clean_chat_utterance, label_for_group


def test_chat_marks_become_plain_text_like_a_real_transcript():
    raw = "&-uh the boy [/] the boy is (.) gettin(g) cookies xxx . \x15123_456\x15"
    assert clean_chat_utterance(raw) == "uh the boy the boy is getting cookies ."


def test_groups_map_to_labels():
    assert label_for_group("ProbableAD") == 1
    assert label_for_group("Control") == 0
    assert label_for_group("Unknown") is None
