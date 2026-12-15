import csv
from io import StringIO
from typing import Any

import streamlit as st

from batch_processing import (
    MAX_COMPLAINTS_PER_UPLOAD,
    MAX_CSV_BYTES,
    get_csv_headers,
    iter_complaint_csv,
)
from predictor_client import predict, predict_batch
from src.recommendations import get_suggested_actions


st.set_page_config(
    page_title="FinRoute AI | Complaint triage",
    page_icon=":material/account_balance:",
    layout="wide",
)

st.title("Complaint triage", icon=":material/account_balance:")
st.caption("FinRoute AI · Complaint classification and staff review support")

PREDICTION_CHUNK_SIZE = 32


def classify_chunk(complaints: list[dict[str, str]]) -> list[dict[str, Any]]:
    predictions = predict_batch(
        [complaint["text"] for complaint in complaints],
        top_k=3,
    )
    return [
        {
            "complaint_id": complaint["complaint_id"],
            "suggested_category": result["label"],
            "category_score": f"{result['confidence']:.4f}",
            "requires_human_review": result["requires_review"],
            "top_matches": " | ".join(
                f"{match['label']} ({match['score']:.1%})"
                for match in result["top_k"]
            ),
            "suggested_staff_actions": " | ".join(
                get_suggested_actions(result["label"])
            ),
        }
        for complaint, result in zip(complaints, predictions, strict=True)
    ]


entry_column, guide_column = st.columns([1.6, 1], gap="large")

with entry_column:
    with st.container(border=True):
        st.subheader("Describe the complaint", icon=":material/edit_note:")
        st.write(
            "Summarize what happened and what outcome you are seeking. "
            "Include the key issue, but leave out sensitive account details."
        )
        with st.form("complaint_analysis"):
            complaint_text = st.text_area(
                "Complaint text",
                height=220,
                placeholder=(
                    "For example: I noticed a charge on my account that I did not "
                    "authorize, and I have not been able to get it reversed."
                ),
                key="complaint_text",
            )
            submitted = st.form_submit_button(
                "Analyze complaint",
                type="primary",
                icon=":material/analytics:",
                width="stretch",
            )

with guide_column:
    with st.container(border=True):
        st.subheader("What to expect", icon=":material/route:")
        st.markdown(
            """
            1. **Suggested category** — the product area that best matches the text.
            2. **Top matches** — the three highest-ranked categories and their scores.
            3. **Review guidance** — whether the model flags the result for human review.
            """
        )
        st.info(
            "Model scores are estimates, not guarantees. A high score does not confirm "
            "that a category is correct.",
            icon=":material/info:",
        )

    with st.container(border=True):
        st.subheader("Before you submit", icon=":material/privacy_tip:")
        st.write(
            "Remove names, account or card numbers, addresses, and other details that "
            "could identify you. Focus on the product and the issue."
        )
        st.caption("Predictions are decision support. Review the complaint before acting.")


def render_suggested_actions(label: str) -> None:
    st.subheader("Suggested next steps for staff")
    for action in get_suggested_actions(label):
        st.markdown(f"- {action}")
    st.caption(
        "These are general, product-category suggestions, not a case-specific resolution. "
        "Verify the complaint and follow your bank's approved policies."
    )


if submitted:
    if not complaint_text.strip():
        st.error("Enter complaint text before analysis.", title="Complaint text required")
    else:
        try:
            result = predict(complaint_text, top_k=3)
        except (ImportError, OSError, RuntimeError, TypeError, ValueError) as exc:
            st.error(
                f"Unable to generate a prediction: {exc}",
                title="Prediction unavailable",
            )
        else:
            st.header("Triage result", icon=":material/assignment_turned_in:")
            if result["requires_review"]:
                st.warning(
                    "Human review recommended. The model found the leading options "
                    "too close to route confidently.",
                    title="Review this complaint",
                )
            else:
                st.success(
                    "The model did not flag this result for escalation. "
                    "Check the suggested category before taking action.",
                    title="No escalation flagged",
                )

            with st.container(border=True):
                category_column, confidence_column = st.columns([1.5, 1])
                category_column.caption("Suggested category")
                category_column.markdown(f"### {result['label']}")
                confidence_column.metric(
                    "Top-category score",
                    f"{result['confidence']:.1%}",
                    help="A model estimate, not a guarantee that the category is correct.",
                )

                if "margin" in result and "margin_threshold" in result:
                    st.caption(
                        f"Top-two score gap: {result['margin']:.1%} · "
                        f"Human-review threshold: {result['margin_threshold']:.1%}"
                    )

                st.subheader("Top matches")
                for rank, item in enumerate(result["top_k"], start=1):
                    st.progress(
                        item["score"],
                        text=f"{rank}. {item['label']} · {item['score']:.1%}",
                    )

                render_suggested_actions(result["label"])

            st.caption(
                "Treat this result as a starting point for review, not a final "
                "determination."
            )

st.divider()
st.subheader("Batch complaint triage", icon=":material/upload_file:")
st.write(
    "Upload a UTF-8 CSV with complaint text for bulk triage. The upload is processed "
    "in bounded batches and is not saved by this app."
)
st.info(
    "Do not upload customer identifiers, account/card numbers, or live bank data to an "
    "unapproved deployment. A 100 MB upload needs substantial server memory; large production "
    "jobs should use a bank-approved asynchronous processing service.",
    icon=":material/privacy_tip:",
)

uploaded_file = st.file_uploader(
    f"Complaint CSV (maximum 100 MB and {MAX_COMPLAINTS_PER_UPLOAD:,} complaints per run)",
    type=["csv"],
    key="complaint_csv",
)

if uploaded_file is not None and uploaded_file.size > MAX_CSV_BYTES:
    st.error("CSV uploads must be 5 MB or smaller.", title="Invalid complaint CSV")
elif uploaded_file is not None:
    try:
        csv_headers = get_csv_headers(uploaded_file)
    except ValueError as exc:
        st.error(str(exc), title="Invalid complaint CSV")
    else:
        text_column = st.selectbox(
            "Complaint text column",
            options=csv_headers,
            key="complaint_text_column",
        )
        id_options = ["Use row number"] + [
            header for header in csv_headers if header != text_column
        ]
        id_choice = st.selectbox(
            "Complaint ID column (optional)",
            options=id_options,
            key="complaint_id_column",
        )
        if st.button(
            "Classify CSV complaints",
            type="primary",
            key="classify_csv",
        ):
            output_rows = []
            complaints = iter_complaint_csv(
                uploaded_file,
                text_column=text_column,
                id_column=None if id_choice == "Use row number" else id_choice,
            )
            batch = []
            classified_count = 0
            processing = st.status("Classifying complaints...", expanded=False)
            try:
                for complaint in complaints:
                    batch.append(complaint)
                    if len(batch) == PREDICTION_CHUNK_SIZE:
                        output_rows.extend(classify_chunk(batch))
                        classified_count += len(batch)
                        batch.clear()
                        processing.update(
                            label=f"Classified {classified_count:,} complaints...",
                            state="running",
                        )

                if batch:
                    output_rows.extend(classify_chunk(batch))
                    classified_count += len(batch)
                processing.update(
                    label=f"Classified {classified_count:,} complaints.",
                    state="complete",
                )
            except (ImportError, OSError, RuntimeError, TypeError, ValueError) as exc:
                processing.update(label="Batch classification failed.", state="error")
                st.error(
                    f"Unable to process the complaint CSV: {exc}",
                    title="Batch classification unavailable",
                )
            else:
                st.success(f"Classified {len(output_rows):,} complaints.")
                st.dataframe(output_rows, hide_index=True, width="stretch")
                output = StringIO(newline="")
                fieldnames = [
                    "complaint_id",
                    "suggested_category",
                    "category_score",
                    "requires_human_review",
                    "top_matches",
                    "suggested_staff_actions",
                ]
                writer = csv.DictWriter(output, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(output_rows)
                st.download_button(
                    "Download classification results",
                    data=output.getvalue().encode("utf-8"),
                    file_name="finroute_classified_complaints.csv",
                    mime="text/csv",
                    key="download_classifications",
                )
