"""공지 색인을 교체할 때 새로 잡는 메모리와 시간. docs/decisions.md 공지 색인의 수치를 다시 만듦.
모델 몫을 빼려고 임베딩은 0 벡터로 대신함. 공지는 홈페이지 본문을 잘라 만든 900건(평균 본문 714자 기준).

    .venv/bin/python scripts/measure_notice_rebuild.py
"""
import sys
import time
import tracemalloc
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app import config  # noqa: E402
from app.corpus import load_aliases, load_docs, notice_doc  # noqa: E402
from app.index import Index  # noqa: E402


class ZeroEmbedder:
    name = "zero"  # 임베딩 파일이 없는 이름이라 실제 파일을 읽지 않음

    def embed_documents(self, texts):
        return [np.zeros(384, dtype=np.float32) for _ in texts]

    def embed_query(self, text):
        return np.zeros(384, dtype=np.float32)


docs, aliases = load_docs(config.DATA_DIR), load_aliases(config.DATA_DIR)
base = Index(docs, aliases, ZeroEmbedder(), config.DATA_DIR, known={})  # known을 주면 파일에 저장하지 않음
base.build()
text = "".join(d.text for d in docs if d.group == "site")
notices = [notice_doc({"key": f"CRAWLED:{i}", "title": f"공지 {i}", "organization": "학생지원팀",
                       "body": text[i * 714:(i + 1) * 714]}) for i in range(900)]
for label, args in (("전체 교체", {"docs": docs + notices}), ("공지만 교체", {"docs": notices, "base": base})):
    tracemalloc.start()
    started = time.time()
    index = Index(aliases=aliases, embedder=ZeroEmbedder(), data_dir=config.DATA_DIR, known=base.known, **args)
    index.build()
    seconds = time.time() - started
    kept, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert index.ready and len(index.docs) == len(docs) + 900
    print(f"{label}: 남는 메모리 {kept / 2**20:.0f}MiB, 최고 {peak / 2**20:.0f}MiB, {seconds:.1f}초(추적 켠 상태)")
    del index
