import math
import os
import re
from dataclasses import dataclass
from typing import Optional

import jieba  # type: ignore


def _try_import_openai():
	try:
		from openai import OpenAI  # type: ignore
		return OpenAI
	except Exception:
		return None


@dataclass
class Summarizer:
	openai_model: str = "gpt-4o-mini"
	use_openai: bool = True

	def summarize_text(
		self,
		text: str,
		video_path: str = "",
		max_characters: int = 800,
	) -> str:
		text = (text or "").strip()
		if not text:
			return "(无可用语音内容)"

		if self.use_openai and os.getenv("OPENAI_API_KEY"):
			try:
				return self._summarize_with_openai(text=text, max_characters=max_characters)
			except Exception:
				# Fall back silently
				pass

		return self._summarize_extractive_zh(text=text, max_sentences=max(3, math.ceil(max_characters / 150)))

	def _summarize_with_openai(self, text: str, max_characters: int) -> str:
		OpenAI = _try_import_openai()
		if OpenAI is None:
			raise RuntimeError("OpenAI SDK not installed")

		client = OpenAI()

		# Chunk long docs to be robust to token limits
		chunks = _chunk_by_chars(text, chunk_size=4000)
		partial_summaries: list[str] = []
		for idx, chunk in enumerate(chunks, start=1):
			prompt = (
				"你是一个专业的视频内容解读助手。请阅读以下转写文本，生成中文要点总结，"
				"要求：1) 重点信息优先；2) 不赘述；3) 保留专有名词与数据；4) 使用简洁条目式；"
				"5) 如果文本包含多语言，以中文输出；\n\n文本：\n" + chunk
			)
			resp = client.chat.completions.create(
				model=self.openai_model,
				messages=[
					{"role": "system", "content": "你是精简而准确的中文总结助手。"},
					{"role": "user", "content": prompt},
				],
				temperature=0.2,
			)
			content = (resp.choices[0].message.content or "").strip()
			partial_summaries.append(content)

		if len(partial_summaries) == 1:
			final_prompt = (
				f"请把以下要点在不超过{max_characters}个中文字符内合成为一段结构化总结，"
				"按主题分组并去重：\n\n" + partial_summaries[0]
			)
		else:
			final_prompt = (
				f"以下是多个分段总结，请在不超过{max_characters}个中文字符内综合去重，"
				"输出简洁分点总结：\n\n" + "\n\n".join(partial_summaries)
			)

		resp2 = client.chat.completions.create(
			model=self.openai_model,
			messages=[
				{"role": "system", "content": "你是精简而准确的中文总结助手。"},
				{"role": "user", "content": final_prompt},
			],
			temperature=0.2,
		)
		return (resp2.choices[0].message.content or "").strip()

	def _summarize_extractive_zh(self, text: str, max_sentences: int = 5) -> str:
		# Very lightweight extractive summarizer for Chinese
		sentences = _split_sentences_cn(text)
		if not sentences:
			return "(无内容)"

		# Tokenize and score by frequency
		stopwords = _basic_zh_stopwords()
		word_freq: dict[str, int] = {}
		sent_tokens: list[list[str]] = []
		for s in sentences:
			words = [w for w in jieba.cut(s) if w and w not in stopwords and len(w.strip()) > 1]
			sent_tokens.append(words)
			for w in words:
				word_freq[w] = word_freq.get(w, 0) + 1

		if not word_freq:
			return "；".join(sentences[: max_sentences])

		# Normalize frequencies
		max_f = max(word_freq.values()) or 1
		for k in list(word_freq.keys()):
			word_freq[k] = word_freq[k] / max_f

		scores = []
		for idx, words in enumerate(sent_tokens):
			score = sum(word_freq.get(w, 0.0) for w in words)
			scores.append((idx, score))

		top = sorted(scores, key=lambda x: x[1], reverse=True)[: max_sentences]
		selected_idxs = sorted([i for i, _ in top])
		picked = [sentences[i] for i in selected_idxs]
		return "。".join(p.strip("。 ") for p in picked)


def _split_sentences_cn(text: str) -> list[str]:
	parts = re.split(r"(?<=[。！？!?])\s*", text)
	return [p.strip() for p in parts if p.strip()]


def _chunk_by_chars(text: str, chunk_size: int = 4000) -> list[str]:
	text = text.strip()
	if len(text) <= chunk_size:
		return [text]
	return [text[i : i + chunk_size] for i in range(0, len(text), chunk_size)]


def _basic_zh_stopwords() -> set[str]:
	# Minimal set; can be extended
	words = {
		"的", "了", "和", "是", "就", "都", "而", "及", "与", "着", "或", "一个", "没有",
		"我们", "你们", "他们", "因此", "然后", "因为", "如果", "但是", "并且", "还有",
		"这个", "那个", "这些", "那些", "以及", "进行", "通过", "可以", "需要", "可能",
		"非常", "比较", "以及", "所以", "同时", "另外", "对于", "关于",
	}
	return set(words)