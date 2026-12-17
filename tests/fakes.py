"""Fake model clients for tests. They replace only the network calls.

FakeClient       - chat model: returns prepared responses, records every request.
FailingClient    - chat model that always raises (network, key or model error).
FakeEmbeddings   - embedding model: a deterministic bag-of-words vector, so
                   texts that share words get similar vectors. Retrieval tests
                   with it check the real store, scoring and MMR code.

Everything else (loader, chunking, store, retrieval, tools, loop, app) is the
real code. Passing tests prove the program logic, not that a real model or
embedding service is reachable or answers well.
"""

import hashlib
import re
from types import SimpleNamespace as NS

DIM = 512
STOP = {"the", "a", "an", "of", "for", "is", "what", "are", "in", "to", "and", "how", "many", "i", "my", "can", "do", "be"}


def tool_call(call_id, name, arguments):
    return NS(id=call_id, function=NS(name=name, arguments=arguments))


def response(content=None, tool_calls=None):
    return NS(choices=[NS(message=NS(content=content, tool_calls=tool_calls))])


class FakeClient:
    def __init__(self, responses):
        self._responses = list(responses)
        self.sent = []
        self.chat = NS(completions=NS(create=self._create))

    def _create(self, **kwargs):
        self.sent.append({**kwargs, "messages": [dict(m) for m in kwargs["messages"]]})
        return self._responses.pop(0)


class FailingClient:
    def __init__(self, message="connection refused"):
        self.message = message
        self.chat = NS(completions=NS(create=self._create))
        self.embeddings = NS(create=self._create)

    def _create(self, **kwargs):
        raise ConnectionError(self.message)


def bag_of_words(text):
    vector = [0.0] * DIM
    for word in re.findall(r"[a-z0-9]+", text.lower()):
        if word in STOP:
            continue
        word = word[:-1] if len(word) > 3 and word.endswith("s") else word
        vector[int(hashlib.md5(word.encode()).hexdigest(), 16) % DIM] += 1.0
    return vector


class FakeEmbeddings:
    def __init__(self):
        self.calls = []
        self.embeddings = NS(create=self._create)

    def _create(self, model, input):
        self.calls.append(list(input))
        # returned in reverse order on purpose: the code must sort by index
        data = [NS(index=i, embedding=bag_of_words(t)) for i, t in enumerate(input)]
        return NS(data=list(reversed(data)))
