from nestom.facts import EXPIRE_AFTER_COMPACTIONS, Fact, apply_changes


def active(facts: list[Fact]) -> list[str]:
    return [fact.text for fact in facts if fact.removed is None]


def test_adds_permanent_and_temporary_facts() -> None:
    facts, log = apply_changes([], "ADD: Name is Sam\nADD TEMPORARY: Fixing auth.py")
    assert facts == [Fact("Name is Sam"), Fact("Fixing auth.py", temporary=True)]
    assert log == ["added: Name is Sam", "added (temporary): Fixing auth.py"]


def test_update_keeps_the_old_value() -> None:
    facts, _ = apply_changes([Fact("Prefers TypeScript")], "UPDATE 1: Prefers Python")
    assert str(facts[0]) == "Prefers Python (before: Prefers TypeScript)"


def test_remove_needs_a_reason_and_keeps_the_fact_archived() -> None:
    facts, _ = apply_changes([Fact("Port is 8417")], "REMOVE 1:")
    assert active(facts) == ["Port is 8417"]
    facts, log = apply_changes(facts, "REMOVE 1: the user asked to forget it")
    assert active(facts) == []
    assert facts[0].removed == "the user asked to forget it"
    assert log == ["removed: Port is 8417 (the user asked to forget it)"]


def test_numbers_never_shift_after_a_removal() -> None:
    facts, _ = apply_changes([Fact("A"), Fact("B")], "REMOVE 1: wrong")
    facts, _ = apply_changes(facts, "UPDATE 2: B2")
    assert [fact.text for fact in facts] == ["A", "B2"]


def test_skips_duplicates_and_nothing() -> None:
    facts = [Fact("Name is Sam")]
    assert apply_changes(facts, "ADD: name is sam.\nNONE\n\n") == (facts, [])


def test_unknown_update_number_is_added_not_lost() -> None:
    facts, _ = apply_changes([Fact("A")], "UPDATE 9: Something new")
    assert active(facts) == ["A", "Something new"]


def test_reads_the_ways_models_format_changes() -> None:
    changes = "- **ADD:** Bold fact\n* UPDATE #1: Updated\n- a plain bullet\nADD: **kwargs is used"
    facts, _ = apply_changes([Fact("Old")], changes)
    assert active(facts) == ["Updated", "Bold fact", "a plain bullet", "**kwargs is used"]


def test_words_that_start_like_commands_are_not_commands() -> None:
    facts, _ = apply_changes([], "Address: 12 Main St\nAdded support for X\nUsed port 80")
    assert active(facts) == ["Address: 12 Main St", "Added support for X", "Used port 80"]


def test_unused_temporary_facts_expire() -> None:
    facts = [Fact("Name is Sam"), Fact("Fixing auth.py", temporary=True)]
    for _ in range(EXPIRE_AFTER_COMPACTIONS - 1):
        facts, _ = apply_changes(facts, "NONE")
    assert active(facts) == ["Name is Sam", "Fixing auth.py"]
    facts, log = apply_changes(facts, "NONE")
    assert active(facts) == ["Name is Sam"]
    assert "not used in the last" in log[0]


def test_using_a_temporary_fact_resets_its_count() -> None:
    facts = [Fact("Fixing auth.py", temporary=True, unused=EXPIRE_AFTER_COMPACTIONS - 1)]
    facts, _ = apply_changes(facts, "USED: 1")
    assert facts[0].unused == 0 and facts[0].removed is None
