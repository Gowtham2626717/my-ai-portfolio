import json
import math
import os
import re
from pathlib import Path

import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from groq import Groq, GroqError


REQUIRED_COLUMNS = {
    "course_id",
    "title",
    "provider",
    "level",
    "hours",
    "skills_taught",
    "prerequisite_id",
}
LEVEL_ORDER = {"beginner": 0, "intermediate": 1, "advanced": 2}


def parse_skills(value):
    if pd.isna(value):
        return []
    return [skill.strip() for skill in re.split(r"[;,]", str(value)) if skill.strip()]


def validate_catalogue(frame):
    if frame.empty:
        raise ValueError("The CSV is empty. Upload a catalogue containing course rows.")

    frame = frame.copy()
    frame.columns = [str(column).strip() for column in frame.columns]
    missing_columns = sorted(REQUIRED_COLUMNS - set(frame.columns))
    if missing_columns:
        raise ValueError(
            "The CSV is missing required columns: " + ", ".join(missing_columns)
        )

    frame = frame[list(sorted(REQUIRED_COLUMNS))].copy()
    for column in REQUIRED_COLUMNS - {"hours"}:
        frame[column] = frame[column].fillna("").astype(str).str.strip()

    problems = []
    for column in ("course_id", "title", "level", "skills_taught"):
        if frame[column].eq("").any():
            problems.append(f"`{column}` contains blank values")

    frame["hours"] = pd.to_numeric(frame["hours"], errors="coerce")
    if frame["hours"].isna().any() or (frame["hours"] <= 0).any():
        problems.append("`hours` must contain positive numbers for every course")

    if frame["course_id"].duplicated().any():
        duplicates = frame.loc[frame["course_id"].duplicated(), "course_id"].unique()
        problems.append("duplicate course IDs: " + ", ".join(duplicates))

    known_ids = set(frame["course_id"])
    unknown_prerequisites = sorted(
        {
            prerequisite
            for prerequisite in frame["prerequisite_id"]
            if prerequisite and prerequisite not in known_ids
        }
    )
    if unknown_prerequisites:
        problems.append(
            "prerequisite IDs not found in the catalogue: "
            + ", ".join(unknown_prerequisites)
        )

    if problems:
        raise ValueError("Catalogue validation failed: " + "; ".join(problems) + ".")

    frame["skills_list"] = frame["skills_taught"].apply(parse_skills)
    return frame.reset_index(drop=True)


def groq_client():
    load_dotenv(Path(__file__).with_name(".env"))
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key:
        raise ValueError(
            "GROQ_API_KEY is not set. Add it to a `.env` file beside app.py "
            "or set it in your environment, then restart Streamlit."
        )
    return Groq(api_key=api_key)


def extract_learning_request(client, goal, current_level, weekly_hours, skills):
    model = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
    response = client.chat.completions.create(
        model=model,
        temperature=0.1,
        response_format={"type": "json_object"},
        messages=[
            {
                "role": "system",
                "content": (
                    "Extract a learning request as JSON. Return exactly these keys: "
                    "goal (string), current_level (string), weekly_hours (number), "
                    "target_skills (array of strings). Choose target_skills only from "
                    "the supplied catalogue skills, matching the user's goal as "
                    "closely as possible. Do not invent skills."
                ),
            },
            {
                "role": "user",
                "content": json.dumps(
                    {
                        "goal": goal,
                        "current_level": current_level,
                        "weekly_hours": weekly_hours,
                        "catalogue_skills": skills,
                    }
                ),
            },
        ],
    )
    content = response.choices[0].message.content
    try:
        result = json.loads(content)
    except (TypeError, json.JSONDecodeError) as error:
        raise ValueError("Groq returned invalid JSON while extracting your request.") from error

    if not isinstance(result, dict):
        raise ValueError("Groq returned an unexpected request format.")
    inferred_skills = result.get("target_skills")
    if not isinstance(inferred_skills, list) or not all(
        isinstance(skill, str) for skill in inferred_skills
    ):
        raise ValueError("Groq did not return target_skills as a list of strings.")

    allowed = {skill.casefold(): skill for skill in skills}
    result["target_skills"] = list(
        dict.fromkeys(
            allowed[skill.strip().casefold()]
            for skill in inferred_skills
            if skill.strip().casefold() in allowed
        )
    )
    result["goal"] = goal
    result["current_level"] = current_level
    result["weekly_hours"] = weekly_hours
    return result


def build_ordered_path(catalogue, selected_levels, desired_skills):
    matching = catalogue[
        catalogue["level"].isin(selected_levels)
        & catalogue["skills_list"].apply(
            lambda course_skills: any(
                skill.casefold() in {item.casefold() for item in course_skills}
                for skill in desired_skills
            )
        )
    ]
    if matching.empty:
        raise ValueError(
            "No courses matched the chosen levels and skills. Select other skills "
            "or levels, or edit the learning goal."
        )

    by_id = catalogue.set_index("course_id", drop=False)
    required_ids = set()

    def include_with_prerequisites(course_id, visiting):
        if course_id in visiting:
            raise ValueError(
                f"A prerequisite cycle was found involving course `{course_id}`."
            )
        if course_id in required_ids:
            return
        visiting.add(course_id)
        prerequisite = by_id.at[course_id, "prerequisite_id"]
        if prerequisite:
            include_with_prerequisites(prerequisite, visiting)
        visiting.remove(course_id)
        required_ids.add(course_id)

    for course_id in matching["course_id"]:
        include_with_prerequisites(course_id, set())

    path = catalogue[catalogue["course_id"].isin(required_ids)].copy()
    path["_catalogue_order"] = path.index

    # Stable Kahn ordering keeps catalogue order while placing prerequisites first.
    remaining = set(required_ids)
    ordered_ids = []
    while remaining:
        ready = [
            course_id
            for course_id in path.loc[
                path["course_id"].isin(remaining)
            ].sort_values("_catalogue_order")["course_id"]
            if not by_id.at[course_id, "prerequisite_id"]
            or by_id.at[course_id, "prerequisite_id"] in ordered_ids
        ]
        if not ready:
            raise ValueError("A prerequisite cycle was found in the selected path.")
        for course_id in ready:
            ordered_ids.append(course_id)
            remaining.remove(course_id)

    return path.set_index("course_id").loc[ordered_ids].reset_index()


def explain_path(client, goal, current_level, path):
    model = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
    course_data = [
        {
            "course_id": row.course_id,
            "title": row.title,
            "level": row.level,
            "skills_taught": row.skills_taught,
            "prerequisite_id": row.prerequisite_id,
        }
        for row in path.itertuples(index=False)
    ]
    response = client.chat.completions.create(
        model=model,
        temperature=0.2,
        response_format={"type": "json_object"},
        messages=[
            {
                "role": "system",
                "content": (
                    "Explain why each supplied course belongs in the learner's "
                    "ordered path, in one concise sentence. Respect the course data "
                    "and prerequisite order. Return JSON with an `explanations` array "
                    "of objects containing `course_id` and `reason`; include every "
                    "course ID exactly once."
                ),
            },
            {
                "role": "user",
                "content": json.dumps(
                    {
                        "goal": goal,
                        "current_level": current_level,
                        "ordered_courses": course_data,
                    }
                ),
            },
        ],
    )
    content = response.choices[0].message.content
    try:
        result = json.loads(content)
    except (TypeError, json.JSONDecodeError) as error:
        raise ValueError("Groq returned invalid JSON while explaining the course path.") from error

    explanations = result.get("explanations") if isinstance(result, dict) else None
    if not isinstance(explanations, list):
        raise ValueError("Groq returned an unexpected course explanation format.")

    explanation_map = {}
    for item in explanations:
        if (
            isinstance(item, dict)
            and isinstance(item.get("course_id"), str)
            and isinstance(item.get("reason"), str)
            and item["reason"].strip()
        ):
            explanation_map[item["course_id"]] = item["reason"].strip()

    missing = [course_id for course_id in path["course_id"] if course_id not in explanation_map]
    if missing:
        raise ValueError(
            "Groq did not explain every course in the path. Missing: "
            + ", ".join(missing)
        )
    return explanation_map


def make_weekly_schedule(path, weekly_hours):
    rows = []
    week = 1
    remaining_this_week = float(weekly_hours)

    for course in path.itertuples(index=False):
        course_remaining = float(course.hours)
        while course_remaining > 1e-9:
            if remaining_this_week <= 1e-9:
                week += 1
                remaining_this_week = float(weekly_hours)

            allocated = min(course_remaining, remaining_this_week)
            rows.append(
                {
                    "Week": week,
                    "Course": f"{course.course_id} — {course.title}",
                    "Hours": round(allocated, 2),
                }
            )
            course_remaining -= allocated
            remaining_this_week -= allocated

    schedule = pd.DataFrame(rows)
    if schedule.empty:
        return schedule
    return (
        schedule.groupby("Week", as_index=False)
        .agg(
            Courses=("Course", lambda values: " | ".join(values)),
            Planned_hours=("Hours", "sum"),
        )
    )


def main():
    st.set_page_config(page_title="AI Learning Path Builder", page_icon="🧭", layout="wide")
    st.title("AI Learning Path Builder")
    st.write(
        "Upload a course catalogue, describe your learning goal, and get a "
        "prerequisite-aware plan with a weekly schedule."
    )

    uploaded_file = st.file_uploader("Upload your course catalogue CSV", type=["csv"])
    if uploaded_file is not None:
        try:
            raw_catalogue = pd.read_csv(uploaded_file)
        except pd.errors.EmptyDataError:
            st.error("The uploaded CSV is empty. Choose a CSV with a header and course rows.")
            st.stop()
        except (pd.errors.ParserError, UnicodeDecodeError) as error:
            st.error(f"Could not read the uploaded CSV: {error}")
            st.stop()
    else:
        default_file = Path(__file__).with_name("course_catalogue.csv")
        if not default_file.exists():
            st.info("Upload a course catalogue CSV to get started.")
            st.stop()
        try:
            raw_catalogue = pd.read_csv(default_file)
        except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError) as error:
            st.error(f"Could not read the bundled course catalogue: {error}")
            st.stop()
        st.caption("Using the bundled course_catalogue.csv. Upload another CSV to replace it.")

    try:
        catalogue = validate_catalogue(raw_catalogue)
    except ValueError as error:
        st.error(str(error))
        st.stop()

    st.subheader("Course catalogue preview")
    st.dataframe(
        catalogue.drop(columns=["skills_list"]),
        use_container_width=True,
        hide_index=True,
    )

    levels = sorted(
        catalogue["level"].unique(),
        key=lambda level: (LEVEL_ORDER.get(level.casefold(), 99), level.casefold()),
    )
    all_skills = sorted(
        {skill for skills in catalogue["skills_list"] for skill in skills},
        key=str.casefold,
    )

    st.subheader("Build your learning path")
    goal = st.text_area(
        "What do you want to learn or achieve?",
        placeholder="For example: I want to learn Python data analysis and build dashboards.",
    )
    left, right = st.columns(2)
    with left:
        current_level = st.selectbox("Your current level", levels)
        selected_levels = st.multiselect(
            "Course levels to include",
            levels,
            default=levels,
            help="Prerequisite courses are included automatically, even if their level is not selected.",
        )
        selected_skills = st.multiselect(
            "Skills to focus on (optional)",
            all_skills,
            help="Selected skills are combined with the skills Groq infers from your goal.",
        )
    with right:
        weekly_hours = st.number_input(
            "Available study hours per week", min_value=1.0, max_value=80.0, value=5.0, step=1.0
        )
        available_weeks = st.number_input(
            "Weeks available for this goal", min_value=1, max_value=260, value=12, step=1
        )

    if st.button("Generate learning path", type="primary"):
        if not goal.strip():
            st.error("Enter a learning goal before generating a path.")
            st.stop()
        if not selected_levels:
            st.error("Select at least one course level.")
            st.stop()

        try:
            client = groq_client()
            request_data = extract_learning_request(
                client,
                goal.strip(),
                current_level,
                float(weekly_hours),
                all_skills,
            )
            desired_skills = list(
                dict.fromkeys(request_data["target_skills"] + selected_skills)
            )
            if not desired_skills:
                raise ValueError(
                    "No catalogue skills could be matched to your goal. Select one or "
                    "more skills manually, then try again."
                )

            path = build_ordered_path(catalogue, selected_levels, desired_skills)
            explanations = explain_path(client, goal.strip(), current_level, path)
        except (ValueError, GroqError) as error:
            st.error(str(error))
            st.stop()

        st.session_state["learning_path_result"] = {
            "request": request_data,
            "path": path,
            "explanations": explanations,
            "inputs": {
                "goal": goal.strip(),
                "current_level": current_level,
                "selected_levels": selected_levels,
                "selected_skills": selected_skills,
                "weekly_hours": float(weekly_hours),
                "available_weeks": int(available_weeks),
                "catalogue": catalogue.drop(columns=["skills_list"]).to_json(
                    orient="records"
                ),
            },
        }

    result = st.session_state.get("learning_path_result")
    current_inputs = {
        "goal": goal.strip(),
        "current_level": current_level,
        "selected_levels": selected_levels,
        "selected_skills": selected_skills,
        "weekly_hours": float(weekly_hours),
        "available_weeks": int(available_weeks),
        "catalogue": catalogue.drop(columns=["skills_list"]).to_json(
            orient="records"
        ),
    }
    if result and result["inputs"] != current_inputs:
        st.info("Your inputs changed. Generate the path again to refresh these results.")
    if result and result["inputs"] == current_inputs:
        request_data = result["request"]
        path = result["path"].copy()
        explanations = result["explanations"]
        path["Why this course"] = path["course_id"].map(explanations)

        st.subheader("Extracted learning request")
        st.json(
            {
                "goal": request_data["goal"],
                "current_level": request_data["current_level"],
                "weekly_hours": request_data["weekly_hours"],
            }
        )
        st.caption(
            "Skills matched from your goal: "
            + ", ".join(request_data["target_skills"])
        )

        st.subheader("Ordered course path")
        st.code(" → ".join(path["course_id"].tolist()), language="text")
        st.dataframe(
            path[
                [
                    "course_id",
                    "title",
                    "provider",
                    "level",
                    "hours",
                    "prerequisite_id",
                    "Why this course",
                ]
            ],
            use_container_width=True,
            hide_index=True,
        )

        total_hours = float(path["hours"].sum())
        available_total_hours = weekly_hours * available_weeks
        estimated_weeks = math.ceil(total_hours / weekly_hours)
        metric_columns = st.columns(3)
        metric_columns[0].metric("Total path hours", f"{total_hours:g} h")
        metric_columns[1].metric(
            "Available study time", f"{available_total_hours:g} h"
        )
        metric_columns[2].metric("Estimated duration", f"{estimated_weeks} weeks")

        if total_hours <= available_total_hours:
            st.success(
                f"This path fits your available time: {total_hours:g} hours across "
                f"{available_weeks} weeks at {weekly_hours:g} hours per week."
            )
        else:
            st.warning(
                f"This path needs {total_hours:g} hours, but you have "
                f"{available_total_hours:g} hours available. At your current pace, "
                f"plan for about {estimated_weeks} weeks."
            )

        st.subheader("Weekly learning schedule")
        st.dataframe(
            make_weekly_schedule(path, weekly_hours),
            use_container_width=True,
            hide_index=True,
        )


if __name__ == "__main__":
    main()
