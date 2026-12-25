"""Reconcile token IDs from tokenizer.json and tokenizer_config.json."""


def token_id(value):
    if type(value) is not int or value < 0:
        raise ValueError("Invalid token ID")

    return value


def _validate_literal(entry):
    if not isinstance(entry, dict):
        raise ValueError("Expected an added token object")

    content = entry.get("content")
    if not isinstance(content, str) or not content:
        raise ValueError("Invalid added token content")

    if type(entry.get("special")) is not bool:
        raise ValueError("Invalid special token flag")

    for flag in ("normalized", "single_word", "lstrip", "rstrip"):
        if flag in entry and type(entry[flag]) is not bool:
            raise ValueError(f"Invalid added token flag: {flag}")


def index_added_tokens(added):
    if not isinstance(added, list):
        raise ValueError("Expected a list of added tokens")

    entries = {}

    for entry in added:
        _validate_literal(entry)
        index = token_id(entry.get("id"))

        if index in entries:
            raise ValueError("Duplicate added token ID")

        entries[index] = entry

    return entries


def decoder_entries(decoder):
    if not isinstance(decoder, dict):
        raise ValueError("Expected an added token mapping")

    entries = {}

    for key, fields in decoder.items():
        index = token_id(int(key))
        if str(index) != key:
            raise ValueError("Invalid added token ID")

        _validate_literal(fields)
        if "id" in fields and token_id(fields["id"]) != index:
            raise ValueError("Conflicting added token ID")

        entries[index] = {**fields, "id": index}

    return entries


def merge_added_tokens(added, decoder):
    by_id = index_added_tokens(added)

    for index, entry in sorted(decoder_entries(decoder).items()):
        if index in by_id and by_id[index] != entry:
            raise ValueError("Conflicting added token metadata")

        by_id[index] = entry

    return list(by_id.values())
