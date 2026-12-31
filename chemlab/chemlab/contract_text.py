"""English help generated from the structure of an asset contract (ids, kinds, schemas, units, ranges, enums, preconditions,
effects, errors, execution).  The contracts' prose is Chinese (function_zh, meaning_zh); it is shown as it is, labelled
"(zh)", next to the generated English.  No manual text is used.
"""
import json
import shlex

KIND_EN = {'device_command': 'device command', 'configuration': 'configuration', 'query': 'query',
           'robot_skill': 'physical action (hands or robot)', 'simulation': 'simulation set-up', 'analysis': 'data analysis'}
ENUM_SHOW = 8


def unit_of(schema):
    u = schema.get('x-unit') if isinstance(schema, dict) else None
    return None if u in (None, '', '1') else u


def _types(schema):
    t = schema.get('type')
    if isinstance(t, list):
        return t
    if t:
        return [t]
    out = []
    for key in ('anyOf', 'oneOf'):
        for s in schema.get(key) or []:
            out += _types(s)
    return out


def _num(v):
    if isinstance(v, float) and v.is_integer() and abs(v) < 1e15:
        return repr(v)
    return json.dumps(v)


def type_short(schema):
    """Compact type for describe: NUM(K, 273.15..583.15), INT(0..10), BOOL, TEXT, {a|b|c}, JSON-LIST, JSON-OBJECT, A|null."""
    if not isinstance(schema, dict):
        return 'JSON'
    for key in ('anyOf', 'oneOf'):
        if schema.get(key):
            parts = []
            for s in schema[key]:
                p = type_short(s)
                if p not in parts:
                    parts.append(p)
            return '|'.join(parts)
    t = schema.get('type')
    if isinstance(t, list):
        return '|'.join(type_short(dict(schema, type=x)) for x in t)
    if 'const' in schema:
        return json.dumps(schema['const'])
    if 'enum' in schema:
        vals = [str(v) if isinstance(v, str) else json.dumps(v) for v in schema['enum']]
        if len(vals) > ENUM_SHOW:
            return '{%s|...(%d)}' % ('|'.join(vals[:ENUM_SHOW - 2]), len(vals))
        return '{%s}' % '|'.join(vals)
    if t in ('number', 'integer'):
        bits = []
        u = unit_of(schema)
        if u:
            bits.append(u)
        lo = schema.get('minimum', schema.get('exclusiveMinimum'))
        hi = schema.get('maximum', schema.get('exclusiveMaximum'))
        if lo is not None or hi is not None:
            rng = '%s..%s' % ('' if lo is None else _num(lo), '' if hi is None else _num(hi))
            if 'exclusiveMinimum' in schema:
                rng = '>' + rng
            bits.append(rng)
        return ('NUM' if t == 'number' else 'INT') + ('(%s)' % ', '.join(bits) if bits else '')
    if t == 'boolean':
        return 'BOOL'
    if t == 'string':
        return 'TEXT'
    if t == 'null':
        return 'null'
    if t == 'array':
        return 'JSON-LIST'
    if t == 'object':
        return 'JSON-OBJECT'
    return 'JSON'


def type_long(schema, indent='    '):
    """Lines describing a schema in full (nested objects and list items included)."""
    lines = []
    if not isinstance(schema, dict):
        return [indent + 'any JSON value']
    head = type_short(schema)
    t = schema.get('type')
    extra = []
    if t == 'string':
        if 'minLength' in schema or 'maxLength' in schema:
            extra.append('length %s..%s' % (schema.get('minLength', 0), schema.get('maxLength', '')))
        if 'pattern' in schema:
            extra.append('pattern %s' % schema['pattern'])
        if 'enum' in schema and len(schema['enum']) > ENUM_SHOW:
            head = 'one of: ' + ', '.join(map(str, schema['enum']))
    if t == 'array':
        if 'minItems' in schema or 'maxItems' in schema:
            extra.append('%s..%s items' % (schema.get('minItems', 0), schema.get('maxItems', '')))
        if schema.get('uniqueItems'):
            extra.append('unique')
    if schema.get('x-reference-conditions'):
        extra.append('reference conditions: %s' % json.dumps(schema['x-reference-conditions'], ensure_ascii=False))
    if schema.get('description'):
        extra.append(str(schema['description']))
    lines.append(indent + head + (' - ' + '; '.join(extra) if extra else ''))
    if t == 'array' and isinstance(schema.get('items'), dict):
        lines.append(indent + 'each item:')
        lines += type_long(schema['items'], indent + '  ')
    if t == 'object' and schema.get('properties'):
        req = set(schema.get('required') or [])
        for k, s in schema['properties'].items():
            lines.append('%s  %s%s:' % (indent, k, '' if k in req else ' (optional)'))
            lines += type_long(s, indent + '    ')
    return lines


def arg_signature(input_schema):
    """'--temperature_k NUM(K, 273.15..583.15) [--hold NUM(s)]' for describe."""
    props = (input_schema or {}).get('properties') or {}
    req = set((input_schema or {}).get('required') or [])
    parts = []
    for k, s in props.items():
        p = '--%s %s' % (k, type_short(s))
        parts.append(p if k in req else '[%s]' % p)
    return ' '.join(parts) if parts else '(no arguments)'


def value_text(v):
    if isinstance(v, str):
        return shlex.quote(v)
    return shlex.quote(json.dumps(v, ensure_ascii=False))


def example_call(inst_id, cap_id, example):
    """Shell lines that call the capability with the contract's example arguments."""
    ex = example if isinstance(example, dict) else {}
    lines = []
    if all(isinstance(v, (str, int, float, bool)) or v is None for v in ex.values()):
        lines.append(' '.join(['chemlab call', inst_id, cap_id] + ['--%s %s' % (k, value_text(v)) for k, v in ex.items()]))
    lines.append('chemlab call %s %s --args %s' % (inst_id, cap_id, shlex.quote(json.dumps(ex, ensure_ascii=False))))
    return lines


def summary_en(cap):
    """One line of English from the structure: kind, execution, what it changes."""
    kind = KIND_EN.get(cap.get('kind'), cap.get('kind') or 'capability')
    ex = cap.get('execution') or {}
    bits = [kind]
    if ex.get('mode') and ex.get('mode') != 'synchronous':
        bits.append('%s, returns an operation id' % ex['mode'])
    if ex.get('cancellation') not in (None, 'unsupported'):
        bits.append('cancellable')
    return ', '.join(bits)


# ------------------------------------------------------------------ why a call was refused, in English
# the codes the instruments use most, said in words (their own texts and the contracts' are often Chinese)
CODE_EN = {
    'INVALID_ARGUMENT': 'an argument is not one it takes, or its value is out of range',
    'REQUEST_CONFLICT': 'this request id was already used for a different call',
    'ACCESS_DENIED': 'this caller may not do that, or the record belongs to somebody else',
    'PRECONDITION_FAILED': 'its present state does not allow it', 'NOT_READY': 'it is not ready for that yet',
    'BUSY': 'it is busy with something else', 'NOT_RUNNING': 'nothing is running', 'UNSUPPORTED': 'this model or set-up does not have that function',
    'PLANT_REQUIRED': 'it has not been set up in this lab', 'NOT_CONFIGURED': 'it has not been set up', 'POWER_OFF': 'it is switched off',
    'STANDBY': 'it is in standby', 'LOCKED': 'it is locked', 'DEVICE_ERROR': 'it reports an error of its own', 'ERROR_PENDING': 'an error is waiting to be confirmed first',
    'UNKNOWN_REFERENCE': 'it does not know that substance, standard or method', 'UNKNOWN_OPERATION': 'no such operation of yours',
    'UNKNOWN_RECORD': 'no such record', 'NOT_FOUND': 'no such entry', 'IN_USE': 'the entry is in use, or the name is taken',
    'NO_SAMPLE': 'there is no sample in it', 'WRONG_PASSWORD': 'wrong user name or password', 'LOGIN_REQUIRED': 'nobody is logged in',
    'PERMISSION_DENIED': 'the logged-in user may not do that', 'MEMORY_FULL': 'its memory is full', 'GAS_EXHAUSTED': 'its gas supply is empty',
    'ABOVE_SAFETY_LIMIT': 'the value is too close to, or above, the safety limit', 'TIMEOUT': 'it took too long',
}


def code_en(code):
    """The code of a refusal in a few English words (CODE_EN, else the code itself read as words)."""
    return CODE_EN.get(code) or str(code).replace('_', ' ').lower()


def is_chinese(text):
    return any('\u4e00' <= ch <= '\u9fff' for ch in str(text or ''))


def _fits(schema, v):
    """True when v fits this one-argument schema: type, enum, const, range, length."""
    if not isinstance(schema, dict):
        return True
    for key in ('anyOf', 'oneOf'):
        if schema.get(key):
            return any(_fits(x, v) for x in schema[key])
    num = isinstance(v, (int, float)) and not isinstance(v, bool)
    ts = _types(schema)
    if ts:
        kind = ('null' if v is None else 'boolean' if isinstance(v, bool) else 'number' if num else 'string' if isinstance(v, str) else
                'array' if isinstance(v, (list, tuple)) else 'object')
        if kind not in ts and not (kind == 'number' and 'integer' in ts and float(v).is_integer()):
            return False
    if 'const' in schema and v != schema['const'] or 'enum' in schema and v not in schema['enum']:
        return False
    if num and (v < schema.get('minimum', v) or v > schema.get('maximum', v) or 'exclusiveMinimum' in schema and v <= schema['exclusiveMinimum']
                or 'exclusiveMaximum' in schema and v >= schema['exclusiveMaximum']):
        return False
    size = len(v) if isinstance(v, (str, list, tuple)) else None
    lo, hi = ('minLength', 'maxLength') if isinstance(v, str) else ('minItems', 'maxItems')
    if size is not None and not schema.get(lo, 0) <= size <= schema.get(hi, size):
        return False
    if isinstance(v, (list, tuple)) and isinstance(schema.get('items'), dict):
        return all(_fits(schema['items'], x) for x in v)
    if isinstance(v, dict) and schema.get('properties'):
        return not argument_problems(schema, v)
    return True


def argument_problems(input_schema, args):
    """[(what is wrong, what to give or None)] of a call's arguments against the capability's input schema: a name it does not take (with the
    one that was probably meant), one that is missing, a value that does not fit.  [] = every argument fits what is declared."""
    import difflib
    props = (input_schema or {}).get('properties') or {}
    out, meant = [], set()

    def takes(k):
        return '--%s %s' % (k, type_short(props[k]))
    if (input_schema or {}).get('additionalProperties') is False:
        for k in args:
            if k in props:
                continue
            free = [x for x in props if x not in args]
            near = ([x for x in free if x.lower() == k.lower()] or [x for x in free if k.lower() in x.lower() or x.lower() in k.lower()][:1]
                    or difflib.get_close_matches(k, free, 1, 0.6))
            meant.update(near)
            out.append(('it takes no argument --%s' % k, 'give %s' % takes(near[0]) if near else
                        'it takes %s' % (arg_signature(input_schema) if props else 'no arguments')))
    whole = any(fix.startswith('it takes') for _, fix in out)              # the whole signature is given: nothing to add to it
    for k in (input_schema or {}).get('required') or []:
        if k not in args and k in props and k not in meant:
            out.append(('the argument --%s is missing' % k, None if whole else 'add %s' % takes(k)))
    for k, v in args.items():
        if k in props and not _fits(props[k], v):
            out.append(('--%s %s does not fit' % (k, value_text(v)[:80]), None if whole else 'give %s' % takes(k)))
    return out
