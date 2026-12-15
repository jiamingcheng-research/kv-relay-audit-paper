# The sender prompts and the GSM8K and ARC-Challenge judger prompts are derived
# from prompts.py of LatentMAS (https://github.com/Gen-Verse/LatentMAS, commit
# 9a9e4d33), Copyright the LatentMAS authors, licensed under the Apache License,
# Version 2.0.
# Changes: the prompts carry only the user turn (the system message comes from
# the backbone spec), and a MedQA judger prompt answers with a FINAL field.
"""The LatentMAS role prompts the natural benchmarks use: every sender role reads the same
question, and only the judger's instructions differ between benchmarks."""

from __future__ import annotations

from kv_relay_audit.tasks.answers import FINAL_SUFFIX
from kv_relay_audit.tasks.base import Role


def sender_prompt(role: Role, question: str) -> str:
    if role == "planner":
        return (
            "You are a Planner Agent. Given an input question, design a clear, step-by-step "
            "plan for how to solve the question.\n\n"
            f"Question: {question}\n\n"
            "Your outlined plan should be concise with a few bulletpoints for each step. "
            "Do not produce the final answer.\n"
            "Now output your plan to solve the question below:\n"
        )
    if role == "critic":
        return (
            f"\nQuestion: {question}\n\n"
            "You are a Critic Agent to evaluate the correctness of the input plan for the given "
            "question and provide helpful feedback for improving the plan.\n"
            "The plan information is provided in latent KV representation format. Review the "
            "plan and question and output:\n"
            "(1) original plan contents\n"
            "(2) constructive feedback on the original plan.\n\n"
            "Format your response as follows:\n"
            "Original Plan: [Copy the provided Planner Agent's plan here]\n"
            "Feedback: [Your detailed feedback to improve the plan here]\n\n"
            "Now, output your response below:\n"
        )
    if role == "refiner":
        return (
            f"\nQuestion: {question}\n\n"
            "You are a Refiner Agent to provide a refined step-by-step plan for solving the "
            "given question.\n"
            "You are provided with:\n"
            "(1) latent-format information: a previous plan with feedback\n"
            "(2) text-format information: the input question you need to solve.\n\n"
            "Based on the input, write a refined and improved plan to solve the question. "
            "Make sure your output plan is correct and concise.\n\n"
            "Now, output your refined plan below:\n"
        )
    raise ValueError(f"unknown sender role: {role}")


_BOXED_JUDGER_PREAMBLE = (
    "\nTarget Question: {question}\n\n"
    "You are a helpful assistant. You are provided with latent information for reference "
    "and a target question to solve. \n\n"
    "The latent information might contain irrelevant contents. Ignore it if it is not "
    "helpful for solving the target question.\n\n"
    "You must reason step-by-step to solve the provided Target Question without outputting "
    "other irrelevant information.\n"
)
_BOXED_JUDGER_CLOSING = (
    "\nNow, reason step by step and output the final answer inside \\boxed{YOUR_FINAL_ANSWER}.\n"
)


def gsm8k_judger_prompt(question: str) -> str:
    return _BOXED_JUDGER_PREAMBLE.format(question=question) + _BOXED_JUDGER_CLOSING


def arc_judger_prompt(question: str) -> str:
    return (
        _BOXED_JUDGER_PREAMBLE.format(question=question)
        + "Your final answer must be selected from A,B,C,D. For example \\boxed{A}. "
        "Do not add any other contents inside the box.\n" + _BOXED_JUDGER_CLOSING
    )


def medqa_judger_prompt(question: str) -> str:
    return (
        f"Target Question: {question}\n\n"
        "You are a helpful assistant. You are provided with latent information for reference "
        "and a target medical multiple-choice question to solve.\n\n"
        "The latent information might contain irrelevant contents. Ignore it if it is not "
        "helpful for solving the target question.\n\n"
        "Reason step by step. Select exactly one answer from A, B, C, or D. Output exactly one "
        "final field as the last non-empty line of the whole output:\n"
        f"{FINAL_SUFFIX}\n"
    )
