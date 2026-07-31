import streamlit as st

from matcher import analyze_match


st.set_page_config(
    page_title="CareerMatch AI",
    page_icon="🎯",
    layout="wide",
)

st.title("CareerMatch AI")
st.caption("Explainable NLP analysis for stronger, more targeted job applications.")

left, right = st.columns(2)
with left:
    resume = st.text_area(
        "Resume",
        height=330,
        placeholder="Paste your resume text here…",
    )
with right:
    job_description = st.text_area(
        "Job description",
        height=330,
        placeholder="Paste the job description here…",
    )

if st.button("Analyze match", type="primary", use_container_width=True):
    try:
        result = analyze_match(resume, job_description)
    except ValueError as error:
        st.warning(str(error))
    else:
        st.subheader("Match report")
        score_col, semantic_col, skills_col = st.columns(3)
        score_col.metric("Overall match", f"{result.score}%")
        semantic_col.metric("Language alignment", f"{result.semantic_score}%")
        skills_col.metric("Required skills covered", f"{result.skill_score}%")
        st.progress(result.score / 100)

        matched_col, missing_col = st.columns(2)
        with matched_col:
            st.markdown("#### Matched skills")
            st.write(", ".join(result.matched_skills) or "No recognized matches yet.")
        with missing_col:
            st.markdown("#### Skills to address")
            st.write(", ".join(result.missing_skills) or "No recognized skill gaps.")

        st.markdown("#### Recommended next steps")
        for recommendation in result.recommendations:
            st.markdown(f"- {recommendation}")

st.divider()
st.caption(
    "Your text is processed locally in this app and is not sent to an external AI service."
)
