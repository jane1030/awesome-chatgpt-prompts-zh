import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import List, Dict, Any

from tqdm import tqdm


# Optional import for local ASR
_DEF_FAST_WHISPER_ERR = None
try:
	from faster_whisper import WhisperModel  # type: ignore
except Exception as _e:  # pragma: no cover
	WhisperModel = None  # type: ignore
	_DEF_FAST_WHISPER_ERR = _e


def transcribe_video_files(
	video_paths: List[str],
	# ASR selection
	asr: str = "auto",  # auto|openai|local
	openai_asr_model: str | None = None,
	# Local faster-whisper args (used only if asr==local)
	model_size: str = "base",
	device: str = "auto",
	compute_type: str = "int8",
	language: str | None = None,
	save_transcripts: bool = False,
) -> List[Dict[str, Any]]:
	"""Transcribe N video files.

	If asr == 'openai' or faster-whisper is unavailable, uses OpenAI Whisper API.
	If asr == 'local', uses faster-whisper (requires the package and PyAV stack).
	"""
	resolved_paths = [str(Path(p).expanduser().resolve()) for p in video_paths]

	chosen_asr = asr
	if chosen_asr == "auto":
		chosen_asr = "local" if (WhisperModel is not None) else "openai"

	if chosen_asr == "local":
		if WhisperModel is None:
			raise RuntimeError(
				"本地转写需要 faster-whisper，但未安装或不可用。错误：" + str(_DEF_FAST_WHISPER_ERR)
			)
		return _transcribe_with_faster_whisper(
			resolved_paths, model_size, device, compute_type, language, save_transcripts
		)

	# Default to OpenAI
	return _transcribe_with_openai(
		resolved_paths,
		model=openai_asr_model or os.getenv("OPENAI_ASR_MODEL", "whisper-1"),
		save_transcripts=save_transcripts,
	)


def _transcribe_with_faster_whisper(
	video_paths: List[str],
	model_size: str,
	device: str,
	compute_type: str,
	language: str | None,
	save_transcripts: bool,
) -> List[Dict[str, Any]]:
	assert WhisperModel is not None
	model = WhisperModel(model_size, device=device, compute_type=compute_type)

	results: List[Dict[str, Any]] = []
	for video_path in tqdm(video_paths, desc="Transcribing (local)"):
		segments_iter, info = model.transcribe(
			video_path,
			language=language,
		)
		segments = list(segments_iter)
		text = "".join(seg.text for seg in segments).strip()
		one = {
			"file": video_path,
			"language": getattr(info, "language", None),
			"language_probability": getattr(info, "language_probability", None),
			"duration": getattr(info, "duration", None),
			"text": text,
			"segments": [
				{"start": s.start, "end": s.end, "text": s.text}
				for s in segments
			],
		}
		results.append(one)
		if save_transcripts:
			_out = _default_transcript_path(video_path)
			with open(_out, "w", encoding="utf-8") as f:
				f.write(text)
	return results


def _transcribe_with_openai(
	video_paths: List[str],
	model: str = "whisper-1",
	save_transcripts: bool = False,
) -> List[Dict[str, Any]]:
	from openai import OpenAI  # type: ignore
	client = OpenAI()

	# temp workspace
	tmp_root = Path(tempfile.mkdtemp(prefix="vs_"))
	results: List[Dict[str, Any]] = []
	try:
		for video_path in tqdm(video_paths, desc="Transcribing (OpenAI)"):
			mp_audio = _extract_audio_to_mp3(video_path, tmp_root)
			with open(mp_audio := str(tmp_audio), "rb") as f:
				resp = client.audio.transcriptions.create(
					model=model,
					file=f,
					response_format="verbose_json",
					timestamp_granularities=["segment"],
				)
			# whisper-1 verbose_json returns text and segments
			text = (getattr(resp, "text", None) or "").strip()
			segments_obj = []
			seg_list = getattr(resp, "segments", None) or []
			for s in seg_list:
				seg = {
					"start": float(getattr(s, "start", 0.0)),
					"end": float(getattr(s, "end", 0.0)),
					"text": str(getattr(s, "text", "")),
				}
				segments_obj.append(seg)

			one = {
				"file": video_path,
				"language": getattr(resp, "language", None),
				"duration": None,
				"text": text,
				"segments": segments_obj,
			}
			results.append(one)

			if save_transcripts:
				_out = _default_transcript_path(video_path)
				with open(_out, "w", encoding="utf-8") as f_out:
					f_out.write(text)
	finally:
		shutil.rmtree(tmp_root, ignore_errors=True)
	return results


def _extract_audio_to_mp3(video_path: str, tmp_root: Path) -> Path:
	out = tmp_root / (Path(video_path).stem + ".tmp.mp3")
	cmd = [
		"ffmpeg", "-y",
		"-i", video_path,
		"-vn",
		"-ac", "1",
		"-ar", "16000",
		"-b:a", "64k",
		str(out),
	]
	subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
	return out


def _default_transcript_path(video_path: str) -> str:
	p = Path(video_path)
	stem = p.stem
	return str(p.with_name(f"{stem}.transcript.txt"))