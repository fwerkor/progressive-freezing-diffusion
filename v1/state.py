"""Minimal committed/tentative state machine for PFD research."""

from dataclasses import dataclass, field


@dataclass
class PFDState:
    committed: list = field(default_factory=list)
    tentative: list = field(default_factory=list)

    def clean_prefix(self):
        return tuple(self.committed)

    def visible(self):
        return tuple(self.committed + self.tentative)

    def revise(self, position, token):
        if position < 0 or position >= len(self.tentative):
            raise IndexError(position)
        self.tentative[position] = token

    def commit(self, count):
        if count < 0 or count > len(self.tentative):
            raise ValueError(count)
        frozen = self.tentative[:count]
        self.committed.extend(frozen)
        self.tentative = self.tentative[count:]
        return tuple(frozen)
