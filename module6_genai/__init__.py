"""Module 5 of the brief (Generative AI): teacher, TA, student and evaluator agents."""

from module6_genai.classroom import GenAIClassroom, LessonResult, run_genai_episode
from module6_genai.llm import ClaudeBackend, TemplateBackend, make_backend

__all__ = ["ClaudeBackend", "GenAIClassroom", "LessonResult", "TemplateBackend", "make_backend", "run_genai_episode"]
