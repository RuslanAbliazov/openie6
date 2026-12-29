"""Padding helpers and a minimal vocabulary, replacing the torchtext legacy API.

The code used `torchtext.data.Field`, `NestedField`, `Example` and `Dataset` only to
pad batches and to map sentence strings to integer ids.  That API was removed in
torchtext 0.9 and torchtext itself is no longer released, so the few behaviours
that were actually used are reproduced here:

* `PadField.pad` pads a batch of integer lists to the longest one, as
  `Field(use_vocab=False, batch_first=True, pad_token=...)` did;
* `PadField(nested=True).pad` pads the inner lists of a batch of label matrices,
  as `NestedField(Field(..., pad_token=-100))` did;
* `PadField(sequential=False)` passes a batch through untouched;
* `build_vocab` collects the distinct values of one attribute, keeping torchtext's
  reserved ids: 0 for `<unk>` and 1 for `<pad>`.
"""


class Vocab:
    """`stoi` / `itos` pair, the only part of torchtext.vocab.Vocab this code uses."""

    def __init__(self, tokens, specials=("<unk>", "<pad>")):
        self.itos = list(specials) + list(tokens)
        self.stoi = {token: index for index, token in enumerate(self.itos)}

    def __len__(self):
        return len(self.itos)


class PadField:
    def __init__(self, pad_token=0, sequential=True, nested=False):
        self.pad_token = pad_token
        self.sequential = sequential
        self.nested = nested
        self.vocab = None

    def pad(self, batch):
        batch = list(batch)
        if not self.sequential or not batch:
            return batch
        if self.nested:
            width = max((len(row) for example in batch for row in example), default=0)
            return [
                [list(row) + [self.pad_token] * (width - len(row)) for row in example]
                for example in batch
            ]
        width = max(len(example) for example in batch)
        return [list(example) + [self.pad_token] * (width - len(example)) for example in batch]

    def build_vocab(self, *example_lists, attr="meta_data"):
        seen, tokens = set(), []
        for examples in example_lists:
            for example in examples:
                value = getattr(example, attr)
                if value not in seen:
                    seen.add(value)
                    tokens.append(value)
        self.vocab = Vocab(tokens)
        return self.vocab


class Example:
    """Attribute holder, as produced by torchtext.data.Example.fromdict."""

    @classmethod
    def fromdict(cls, values, fields):
        example = cls()
        for key, (attr, _field) in fields.items():
            setattr(example, attr, values[key])
        return example
