#pragma once

#include "json_layout.h"

namespace json {

// Each new word starts empty, including in uninitialized draft storage.
__device__ inline void set_frame(uint* stack, uint index, bool array) {
    uint& word = stack[index / 32];
    uint bit = 1u << (index % 32);
    uint prefix = index % 32 == 0 ? 0 : word & ~bit;
    word = prefix | (array ? bit : 0);
}

// Candidates inherit a read-only stack. Only frames pushed within this token
// need scratch storage.
struct Cursor {
    State state;
    const uint* stack;
    uint inherited;
    uint pushed[token_words];
    bool dynamic;

    __device__ bool push(bool array) {
        dynamic = true;
        uint i = state.depth++ - inherited;
        set_frame(pushed, i, array);
        state.mode = array ? Array : Object;

        return true;
    }

    __device__ bool is_array(uint i) const {
        if (i < inherited)
            return (stack[i / 32] >> (i % 32)) & 1;

        i -= inherited;

        return (pushed[i / 32] >> (i % 32)) & 1;
    }

    __device__ bool delimiter(uint c) {
        if (c != ',' && c != ']' && c != '}')
            return false;

        dynamic = true;
        if (!state.depth)
            return false;

        bool array = is_array(state.depth - 1);
        if (c == ',') {
            state.mode = array ? Value : Key;
            return true;
        }

        if (c != (array ? ']' : '}'))
            return false;

        if (--state.depth < inherited)
            inherited = state.depth;

        state.mode = state.depth ? After : Complete;

        return true;
    }

    __device__ bool expect(uint c, uint expected, Mode next) {
        state.mode = next;
        return c == expected;
    }

    __device__ bool start_value(uint c, bool digit) {
        switch (c) {
        case '{':
            return push(false);
        case '[':
            return push(true);
        case '"':
            state.key = 0;
            state.mode = String;
            return true;
        case 't':
            state.mode = TrueR;
            return true;
        case 'f':
            state.mode = FalseA;
            return true;
        case 'n':
            state.mode = NullU;
            return true;
        case '-':
            state.mode = Minus;
            return true;
        default:
            state.mode = c == '0' ? Zero : Integer;
            return digit;
        }
    }

    __device__ bool in_string(uint c, bool digit) {
        switch (state.mode) {
        case String:
            if (c < 32 || (c >= 128 && c < 192) || c >= 248)
                return false;

            if (c == '"')
                state.mode = state.key ? Colon : After;
            else if (c == '\\')
                state.mode = Escape;
            else if (c >= 240)
                state.mode = Utf3;
            else if (c >= 224)
                state.mode = Utf2;
            else if (c >= 192)
                state.mode = Utf1;

            return true;

        case Escape:
            if (c == 'u') {
                state.mode = Hex4;
                return true;
            }

            state.mode = String;
            return c == '"' || c == '\\' || c == '/' || c == 'b' || c == 'f' || c == 'n' ||
                   c == 'r' || c == 't';

        case Hex4:
        case Hex3:
        case Hex2:
        case Hex1:
            state.mode = state.mode == Hex1 ? String : Mode(state.mode + 1);
            return digit || (c >= 'A' && c <= 'F') || (c >= 'a' && c <= 'f');

        case Utf3:
        case Utf2:
        case Utf1:
            state.mode = state.mode == Utf1 ? String : Mode(state.mode + 1);
            return (c & 192) == 128;

        default:
            return false;
        }
    }

    __device__ bool in_number(uint c, bool digit, bool space) {
        switch (state.mode) {
        case Minus:
            state.mode = c == '0' ? Zero : Integer;
            return digit;

        case Dot:
            state.mode = Fraction;
            return digit;

        case Exponent:
            if (c == '+' || c == '-') {
                state.mode = Sign;
                return true;
            }
            [[fallthrough]];
        case Sign:
            state.mode = Digits;
            return digit;

        case Integer:
        case Zero:
        case Fraction:
        case Digits:
            if (digit)
                return state.mode != Zero;

            if (c == '.' && (state.mode == Integer || state.mode == Zero)) {
                state.mode = Dot;
                return true;
            }

            if ((c == 'e' || c == 'E') && state.mode != Digits) {
                state.mode = Exponent;
                return true;
            }

            state.mode = After;
            return space || delimiter(c);

        default:
            return false;
        }
    }

    __device__ bool step(uint c) {
        bool digit = c >= '0' && c <= '9';
        bool space = c == ' ' || c == '\n' || c == '\r' || c == '\t';

        if (state.mode >= String && state.mode <= Utf1)
            return in_string(c, digit);

        if (state.mode >= Minus && state.mode <= Digits)
            return in_number(c, digit, space);

        switch (state.mode) {
        case Root:
            return c == '{' && push(false);

        case Object:
            if (c == '}')
                return delimiter(c);

            // An object starts with a key unless it is empty.
            [[fallthrough]];

        case Key:
            if (space)
                return true;

            state.key = 1;
            return expect(c, '"', String);

        case Colon:
            return space || expect(c, ':', Value);

        case Array:
            if (c == ']')
                return delimiter(c);

            // A nonempty array starts with a value.
            [[fallthrough]];

        case Value:
            if (space)
                return true;

            return start_value(c, digit);

        case TrueR:
            return expect(c, 'r', TrueU);
        case TrueU:
            return expect(c, 'u', TrueE);
        case TrueE:
            return expect(c, 'e', After);

        case FalseA:
            return expect(c, 'a', FalseL);
        case FalseL:
            return expect(c, 'l', FalseS);
        case FalseS:
            return expect(c, 's', FalseE);
        case FalseE:
            return expect(c, 'e', After);

        case NullU:
            return expect(c, 'u', NullL);
        case NullL:
            return expect(c, 'l', NullEnd);
        case NullEnd:
            return expect(c, 'l', After);

        case After:
            return space || delimiter(c);

        default:
            return false;
        }
    }
};

} // namespace json
