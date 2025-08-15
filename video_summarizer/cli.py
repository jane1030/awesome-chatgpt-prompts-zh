import argparse
import json
import os
from pathlib import Path
from typing import List, Dict, Any

from dotenv import load_dotenv

from .transcribe import transcribe_video_files
from .summarize import Summarizer

# Load .env early so argparse defaults can see env vars
load_dotenv()


def _parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser(
		prog="video_summarizer",
		description="Transcribe N video files and produce a concise Chinese summary."
	)
	parser.add_argument(
		"videos",
		nargs="+",
		help="Paths to video files to summarize",
		type=str,
	)
	parser.add_argument(
		"--asr",
		choices=["auto", "openai", "local"],
		default=os.getenv("ASR_MODE", "auto"),
		help="ASR backend: auto (default), openai (cloud), local (faster-whisper)",
	)
	parser.add_argument(
		"--openai-asr-model",
		default=os.getenv("OPENAI_ASR_MODEL", "whisper-1"),
		help="OpenAI ASR model when --asr=openai (e.g., whisper-1)",
	)
	parser.add_argument(
		"--whisper-model",
		default=os.getenv("WHISPER_MODEL", "base"),
		help="Local faster-whisper model size/path (tiny, base, small, medium, large-v2, etc.)",
	)
	parser.add_argument(
		"--device",
		default=os.getenv("WHISPER_DEVICE", "auto"),
		help="Device for faster-whisper (auto, cpu, cuda)"
	)
	parser.add_argument(
		"--compute-type",
		default=os.getenv("WHISPER_COMPUTE_TYPE", "int8"),
		help="Compute type for faster-whisper (default, int8, int8_float16, float16, etc.)",
	)
	parser.add_argument(
		"--language",
		default=os.getenv("WHISPER_LANGUAGE"),
		help="Force language code (e.g., zh, en). Leave empty for auto-detect.",
	)
	parser.add_argument(
		"--max-chars",
		type=int,
		default=int(os.getenv("SUMMARY_MAX_CHARS", 800)),
		help="Target max characters for the final overall summary.",
	)
	parser.add_argument(
		"--model",
		default=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
		help="OpenAI model for summarization if OPENAI_API_KEY is set.",
	)
	parser.add_argument(
		"--no-openai",
		action="store_true",
		help="Disable OpenAI usage even if OPENAI_API_KEY is present.",
	)
	parser.add_argument(
		"--per-video",
		action="store_true",
		help="Also print per-video summaries in addition to the overall summary.",
	)
	parser.add_argument(
		"--save-transcripts",
		action="store_true",
		help="Save per-video raw transcript .txt next to each video.",
	)
	parser.add_argument(
		"--output",
		type=str,
		default="video_summaries.json",
		help="Path to JSON output file containing transcripts and summaries.",
	)
	return parser.parse_args()


def _normalize_paths(paths: List[str]) -> List[str]:
	return [str(Path(p).expanduser().resolve()) for p in paths]


def main() -> None:
	args = _parse_args()
	video_paths = _normalize_paths(args.videos)

	# 1) Transcribe
	transcription_results = transcribe_video_files(
		video_paths=video_paths,
		asr=args.asr,
		openai_asr_model=args.openai_asr_model,
		model_size=args.whisper_model,
		device=args.device,
		compute_type=args.compute_type,
		language=args.language,
		save_transcripts=args.save_transcripts,
	)

	# 2) Summarize
	use_openai = (os.getenv("OPENAI_API_KEY") is not None) and (not args.no_openai)
	summarizer = Summarizer(openai_model=args.model, use_openai=use_openai)

	per_video_summaries: List[Dict[str, Any]] = []
	for item in transcription_results:
		per_summary = summarizer.summarize_text(
			text=item["text"],
			video_path=item["file"],
			max_characters=min(600, args.max_chars),
		)
		per_video_summaries.append({
			"file": item["file"],
			"summary": per_summary,
			"language": item.get("language"),
			"duration": item.get("duration"),
		})

	combined_text = "\n\n".join([r["text"] for r in transcription_results])
	overall_summary = summarizer.summarize_text(
		text=combined_text,
		video_path="ALL",
		max_characters=args.max_chars,
	)

	# 3) Output
	result_obj = {
		"overall_summary": overall_summary,
		"per_video": per_video_summaries,
		"transcripts": [
			{
				"file": r["file"],
				"language": r.get("language"),
				"duration": r.get("duration"),
				"text": r["text"],
				"segments": r.get("segments", []),
			}
			for r in transcription_results
		],
	}

	with open(args.output, "w", encoding="utf-8") as f:
		json.dump(result_obj, f, ensure_ascii=False, indent=2)

	# Print to console
	print("\n===== 总结（所有视频） =====\n")
	print(overall_summary)

	if args.per_video:
		print("\n===== 分视频总结 =====\n")
		for pv in per_video_summaries:
			print(f"【{pv['file']}】\n{pv['summary']}\n")