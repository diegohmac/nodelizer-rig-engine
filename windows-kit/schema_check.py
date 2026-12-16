"""Checks one value against protocol.schema.json with Python's standard library alone.

The packaged Python has no jsonschema, and the copy on PyPI needs a compiled, unsigned module that
Smart App Control would block. This covers exactly the keywords the protocol's schema uses, and stops
on any other, so a keyword it doesn't know can never pass unchecked. tests/test_windows_kit.py holds it
to the same answers as jsonschema.
"""
import re

NOTES = {"$schema", "$id", "$defs", "title", "description"}
CHECKS = {"$ref", "type", "const", "enum", "minimum", "maximum", "pattern", "maxItems", "items", "required",
          "properties", "additionalProperties", "unevaluatedProperties", "allOf", "anyOf", "oneOf", "not", "if", "then",
          "else"}


def _number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


TYPES = {
    "object": lambda v: isinstance(v, dict),
    "array": lambda v: isinstance(v, list),
    "string": lambda v: isinstance(v, str),
    "boolean": lambda v: isinstance(v, bool),
    "null": lambda v: v is None,
    "number": _number,
    "integer": lambda v: _number(v) and v == int(v),
}


def _same(a, b):
    """JSON's equality: true is not 1, at any depth."""
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(map(_same, a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same(a[key], b[key]) for key in a)
    return a == b


class Schema:
    def __init__(self, root):
        self.root = root
        self._known(root)

    def errors(self, value):
        """What is wrong with the value, or an empty list."""
        return self._check(self.root, value, "line")[0]

    def _known(self, schema):
        """Every keyword of every schema in here is one this file checks."""
        if isinstance(schema, bool):
            return
        unknown = schema.keys() - NOTES - CHECKS
        if unknown:
            raise ValueError(f"schema_check.py doesn't know {sorted(unknown)}")
        for name in ("$defs", "properties"):
            for inner in schema.get(name, {}).values():
                self._known(inner)
        for name in ("allOf", "anyOf", "oneOf"):
            for inner in schema.get(name, []):
                self._known(inner)
        for name in ("items", "additionalProperties", "unevaluatedProperties", "not", "if", "then", "else"):
            if name in schema:
                self._known(schema[name])

    def _resolve(self, ref):
        if not ref.startswith("#/"):
            raise ValueError(f"schema_check.py can't follow {ref}")
        found = self.root
        for part in ref[2:].split("/"):
            found = found[part]
        return found

    def _check(self, schema, value, where):
        """The errors, and the names of the value's properties this schema has looked at."""
        if schema is True:
            return [], set()
        if schema is False:
            return [f"{where}: nothing is allowed here"], set()
        errors, seen = [], set()

        def apply(inner):
            found, names = self._check(inner, value, where)
            if not found:
                seen.update(names)
            return found

        if "$ref" in schema:
            errors += apply(self._resolve(schema["$ref"]))
        if "type" in schema:
            names = schema["type"] if isinstance(schema["type"], list) else [schema["type"]]
            if not any(TYPES[name](value) for name in names):
                errors.append(f"{where}: {value!r} is not {' or '.join(names)}")
        if "const" in schema and not _same(value, schema["const"]):
            errors.append(f"{where}: {value!r} is not {schema['const']!r}")
        if "enum" in schema and not any(_same(value, choice) for choice in schema["enum"]):
            errors.append(f"{where}: {value!r} is not one of {schema['enum']!r}")
        if _number(value):
            if "minimum" in schema and value < schema["minimum"]:
                errors.append(f"{where}: {value!r} is below {schema['minimum']}")
            if "maximum" in schema and value > schema["maximum"]:
                errors.append(f"{where}: {value!r} is above {schema['maximum']}")
        if isinstance(value, str) and "pattern" in schema and not re.search(schema["pattern"], value):
            errors.append(f"{where}: {value!r} does not match {schema['pattern']}")
        if isinstance(value, list):
            if "maxItems" in schema and len(value) > schema["maxItems"]:
                errors.append(f"{where}: {len(value)} items, more than {schema['maxItems']}")
            if "items" in schema:
                for index, item in enumerate(value):
                    errors += self._check(schema["items"], item, f"{where}[{index}]")[0]
        if isinstance(value, dict):
            errors += [f"{where}: {name!r} is missing" for name in schema.get("required", []) if name not in value]
            properties = schema.get("properties", {})
            for name in properties.keys() & value.keys():
                errors += self._check(properties[name], value[name], f"{where}.{name}")[0]
                seen.add(name)
            if "additionalProperties" in schema:
                for name in value.keys() - properties.keys():
                    errors += self._check(schema["additionalProperties"], value[name], f"{where}.{name}")[0]
                    seen.add(name)
        for inner in schema.get("allOf", []):
            errors += apply(inner)
        if "anyOf" in schema:
            if all([apply(inner) for inner in schema["anyOf"]]):  # a list, so every branch is looked at
                errors.append(f"{where}: matches none of anyOf")
        if "oneOf" in schema:
            found = [self._check(inner, value, where) for inner in schema["oneOf"]]
            right = [names for wrong, names in found if not wrong]
            if len(right) == 1:
                seen |= right[0]
            else:
                nearest = min((wrong for wrong, _ in found if wrong), key=len, default=[])
                errors.append(f"{where}: matches {len(right)} of oneOf" + (f" ({'; '.join(nearest[:2])})" if not right
                                                                           else ""))
        if "not" in schema and not self._check(schema["not"], value, where)[0]:
            errors.append(f"{where}: matches what it must not")
        if "if" in schema:
            wrong, names = self._check(schema["if"], value, where)
            if not wrong:
                seen |= names
            branch = "else" if wrong else "then"
            if branch in schema:
                errors += apply(schema[branch])
        if isinstance(value, dict) and "unevaluatedProperties" in schema:
            for name in value.keys() - seen:
                errors += self._check(schema["unevaluatedProperties"], value[name], f"{where}.{name}")[0]
                seen.add(name)
        return errors, seen
