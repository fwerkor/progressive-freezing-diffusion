"""Layer-local committed/tentative recurrent state for Qwen4 PFD."""

from dataclasses import dataclass


@dataclass
class RecurrentBlockState:
    committed: object = None
    tentative: object = None

    def start(self, initial):
        self.tentative = initial

    def revise(self, state):
        self.tentative = state

    def commit(self):
        if self.tentative is not None:
            import torch
            self.committed = (
                self.tentative.clone() if torch.is_tensor(self.tentative)
                else self.tentative
            )
            self.tentative = None
        return self.committed


class Qwen4StateStack:
    def __init__(self, layers):
        self.layers = {layer: RecurrentBlockState() for layer in layers}

    def begin(self, initial_states):
        for layer, state in initial_states.items():
            self.layers[layer].start(state)

    def update(self, layer, state):
        self.layers[layer].revise(state)

    def commit(self):
        return {layer: state.commit() for layer, state in self.layers.items()}
