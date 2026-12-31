# Sample CoTs — Invented-Lexicon SFT (lexicon_sft_v1)

## Seed 0 — `0%` SFT (acc=0.63, full_lex=0.0)

```text
<think>
Start: Alice in lab holding red key; Bob in vault holding blue pass; Carol in deck holding gold coin; Dave in hall holding nothing.
Step 1: Check Dave in vault: false (in hall), otherwise Dave and Bob swap rooms. Now Dave is in vault; Bob is in hall.
Step 2: Bob and Alice trade items. Now Bob holds red key in hall; Alice holds blue pass in lab.
Step 3: Dave moves to vault (still holding nothing).
Step 4: Bob and Dave swap rooms, keeping items. Now Bob is in vault holding red key; Dave is in hall holding nothing.
Step 5: Dave moves to deck (still holding nothing).
Step 6: Bob and Alice swap rooms, keeping items. Now Bob is in lab holding red key; Alice is in vault holding blue pass.
Final state: Alice in vault holding blue pass; Bob in lab holding red key; Carol in deck holding gold coin; Dave in deck holding nothing.
</think>
<answer>alice:vault:blue pass,bob:lab:red key,carol:de
```

## Seed 0 — `50%` SFT (acc=0.614, act_lex=1.0, full_lex=0.483)
```text
<think>
Start: Alice in teza holding red kope; Qahi in vault holding blue vuha; Foru in xisa holding gold qavo; Neka in hall holding bami.
Step 1: Check Neka in vault: false (in hall), otherwise Neka and Qahi kofo rooms. Now Neka is in vault; Qahi is in hall.
Step 2: Qahi and Alice jami items. Now Qahi holds red kope in hall; Alice holds blue vuha in teza.
Step 3: Neka moves to vault (still holding bami).
Step 4: Qahi and Neka kofo rooms, keeping items. Now Qahi is in vault holding red kope; Neka is in hall holding bami.
Step 5: Neka moves to xisa (still holding bami).
Step 6: Qahi and Alice kofo rooms, keeping items. Now Qahi is in teza holding red kope; Alice is in vault holding blue vuha.
Final state: Alice in vault holding blue vuha; Qahi in teza holding red kope; Foru in xisa holding gold qavo; Neka in xisa holding bami.
</think>
<answer>alice:vault:blue pass,bob:lab:red key,carol:d
```

## Seed 0 — `100%` SFT (acc=0.59, act_lex=1.0, full_lex=1.0)
```text
<think>
Naso: Suha in teza kema xole kope; Qahi in zolu kema fako vuha; Foru in xisa kema gold qavo; Neka in wulu kema bami.
Step 1: Check Neka in zolu: false (in wulu), xobe Neka and Qahi kofo nura. Now Neka is in zolu; Qahi is in wulu.
Step 2: Qahi and Suha jami levu. Now Qahi qeto xole kope in wulu; Suha qeto fako vuha in teza.
Step 3: Neka tuhi to zolu (still kema bami).
Step 4: Qahi and Neka kofo nura, tize levu. Now Qahi is in zolu kema xole kope; Neka is in wulu kema bami.
Step 5: Neka tuhi to xisa (still kema bami).
Step 6: Qahi and Suha kofo nura, tize levu. Now Qahi is in teza kema xole kope; Suha is in zolu kema fako vuha.
Xohe state: Suha in zolu kema fako vuha; Qahi in teza kema xole kope; Foru in xisa kema gold qavo; Neka in xisa kema bami.
</think>
<answer>alice:vault:blue pass,bob:lab:red key,carol:deck:gold coin,dave:deck:nothing</answer>
```

## Seed 1 — `0%` SFT (acc=0.642, full_lex=0.0)

```text
<think>
Start: Alice in lab holding red key; Bob in vault holding blue pass; Carol in deck holding gold coin; Dave in hall holding nothing.
Step 1: Check Dave in vault: false (in hall), otherwise Dave and Bob swap rooms. Now Dave is in vault; Bob is in hall.
Step 2: Bob and Alice trade items. Now Bob holds red key in hall; Alice holds blue pass in lab.
Step 3: Dave moves to vault (still holding nothing).
Step 4: Bob and Dave swap rooms, keeping items. Now Bob is in vault holding red key; Dave is in hall holding nothing.
Step 5: Dave moves to deck (still holding nothing).
Step 6: Bob and Alice swap rooms, keeping items. Now Bob is in lab holding red key; Alice is in vault holding blue pass.
Final state: Alice in vault holding blue pass; Bob in lab holding red key; Carol in deck holding gold coin; Dave in deck holding nothing.
</think>
<answer>alice:vault:blue pass,bob:lab:red key,carol:de
```

## Seed 1 — `50%` SFT (acc=0.64, act_lex=1.0, full_lex=0.4823)
```text
<think>
Start: Alice in teza holding red kope; Qahi in vault holding blue vuha; Foru in xisa holding gold qavo; Neka in hall holding bami.
Step 1: Check Neka in vault: false (in hall), otherwise Neka and Qahi kofo rooms. Now Neka is in vault; Qahi is in hall.
Step 2: Qahi and Alice jami items. Now Qahi holds red kope in hall; Alice holds blue vuha in teza.
Step 3: Neka moves to vault (still holding bami).
Step 4: Qahi and Neka kofo rooms, keeping items. Now Qahi is in vault holding red kope; Neka is in hall holding bami.
Step 5: Neka moves to xisa (still holding bami).
Step 6: Qahi and Alice kofo rooms, keeping items. Now Qahi is in teza holding red kope; Alice is in vault holding blue vuha.
Final state: Alice in vault holding blue vuha; Qahi in teza holding red kope; Foru in xisa holding gold qavo; Neka in xisa holding bami.
</think>
<answer>alice:vault:blue pass,bob:lab:red key,carol:d
```

## Seed 1 — `100%` SFT (acc=0.608, act_lex=1.0, full_lex=1.0)
```text
<think>
Naso: Suha in teza kema xole kope; Qahi in zolu kema fako vuha; Foru in xisa kema gold qavo; Neka in wulu kema bami.
Step 1: Check Neka in zolu: false (in wulu), xobe Neka and Qahi kofo nura. Now Neka is in zolu; Qahi is in wulu.
Step 2: Qahi and Suha jami levu. Now Qahi qeto xole kope in wulu; Suha qeto fako vuha in teza.
Step 3: Neka tuhi to zolu (still kema bami).
Step 4: Qahi and Neka kofo nura, tize levu. Now Qahi is in zolu kema xole kope; Neka is in wulu kema bami.
Step 5: Neka tuhi to xisa (still kema bami).
Step 6: Qahi and Suha kofo nura, tize levu. Now Qahi is in teza kema xole kope; Suha is in zolu kema fako vuha.
Xohe state: Suha in zolu kema fako vuha; Qahi in teza kema xole kope; Foru in xisa kema gold qavo; Neka in xisa kema bami.
</think>
<answer>alice:vault:blue pass,bob:lab:red key,carol:deck:gold coin,dave:deck:nothing</answer>
```

## Seed 2 — `0%` SFT (acc=0.65, full_lex=0.0)

```text
<think>
Start: Alice in lab holding red key; Bob in vault holding blue pass; Carol in deck holding gold coin; Dave in hall holding nothing.
Step 1: Check Dave in vault: false (in hall), otherwise Dave and Bob swap rooms. Now Dave is in vault; Bob is in hall.
Step 2: Bob and Alice trade items. Now Bob holds red key in hall; Alice holds blue pass in lab.
Step 3: Dave moves to vault (still holding nothing).
Step 4: Bob and Dave swap rooms, keeping items. Now Bob is in vault holding red key; Dave is in hall holding nothing.
Step 5: Dave moves to deck (still holding nothing).
Step 6: Bob and Alice swap rooms, keeping items. Now Bob is in lab holding red key; Alice is in vault holding blue pass.
Final state: Alice in vault holding blue pass; Bob in lab holding red key; Carol in deck holding gold coin; Dave in deck holding nothing.
</think>
<answer>alice:vault:blue pass,bob:lab:red key,carol:de
```

## Seed 2 — `50%` SFT (acc=0.604, act_lex=1.0, full_lex=0.4836)
```text
<think>
Start: Alice in teza holding red kope; Qahi in vault holding blue vuha; Foru in xisa holding gold qavo; Neka in hall holding bami.
Step 1: Check Neka in vault: false (in hall), otherwise Neka and Qahi kofo rooms. Now Neka is in vault; Qahi is in hall.
Step 2: Qahi and Alice jami items. Now Qahi holds red kope in hall; Alice holds blue vuha in teza.
Step 3: Neka moves to vault (still holding bami).
Step 4: Qahi and Neka kofo rooms, keeping items. Now Qahi is in vault holding red kope; Neka is in hall holding bami.
Step 5: Neka moves to xisa (still holding bami).
Step 6: Qahi and Alice kofo rooms, keeping items. Now Qahi is in teza holding red kope; Alice is in vault holding blue vuha.
Final state: Alice in vault holding blue vuha; Qahi in teza holding red kope; Foru in xisa holding gold qavo; Neka in xisa holding bami.
</think>
<answer>alice:vault:blue pass,bob:lab:red key,carol:d
```

## Seed 2 — `100%` SFT (acc=0.618, act_lex=1.0, full_lex=1.0)
```text
<think>
Naso: Suha in teza kema xole kope; Qahi in zolu kema fako vuha; Foru in xisa kema gold qavo; Neka in wulu kema bami.
Step 1: Check Neka in zolu: false (in wulu), xobe Neka and Qahi kofo nura. Now Neka is in zolu; Qahi is in wulu.
Step 2: Qahi and Suha jami levu. Now Qahi qeto xole kope in wulu; Suha qeto fako vuha in teza.
Step 3: Neka tuhi to zolu (still kema bami).
Step 4: Qahi and Neka kofo nura, tize levu. Now Qahi is in zolu kema xole kope; Neka is in wulu kema bami.
Step 5: Neka tuhi to xisa (still kema bami).
Step 6: Qahi and Suha kofo nura, tize levu. Now Qahi is in teza kema xole kope; Suha is in zolu kema fako vuha.
Xohe state: Suha in zolu kema fako vuha; Qahi in teza kema xole kope; Foru in xisa kema gold qavo; Neka in xisa kema bami.
</think>
<answer>alice:vault:blue pass,bob:lab:red key,carol:deck:gold coin,dave:deck:nothing</answer>
```
