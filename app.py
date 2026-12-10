import io
import sqlite3
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

st.title("Student Performance Analysis and Management System")

raw_df = pd.read_csv("StudentPerformanceFactors.csv")
df = raw_df.copy()

for col in df.columns:
    if df[col].isnull().sum() > 0:
        df[col] = df[col].fillna(df[col].mode()[0])

df["Study_Efficiency"] = round(df["Exam_Score"] / df["Hours_Studied"], 2)


def get_category(score):
    if score >= 80:
        return "Excellent"
    elif score >= 60:
        return "Good"
    else:
        return "Needs Improvement"


df["Performance_Category"] = df["Exam_Score"].apply(get_category)

conn = sqlite3.connect("student_performance.db")
cur = conn.cursor()

cur.execute("""
    CREATE TABLE IF NOT EXISTS student (
        Student_ID INTEGER PRIMARY KEY AUTOINCREMENT,
        Gender TEXT,
        Age INTEGER,
        Hours_Studied INTEGER,
        Attendance INTEGER,
        Parental_Involvement TEXT,
        Access_to_Resources TEXT,
        Motivation_Level TEXT,
        Previous_Scores INTEGER,
        Exam_Score INTEGER
    )
""")

cur.execute("SELECT COUNT(*) FROM student")
if cur.fetchone()[0] == 0:
    for i in range(len(df)):
        row = df.iloc[i]
        cur.execute(
            """INSERT INTO student (Gender, Age, Hours_Studied, Attendance,
               Parental_Involvement, Access_to_Resources, Motivation_Level,
               Previous_Scores, Exam_Score)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (row["Gender"], None, int(row["Hours_Studied"]), int(row["Attendance"]),
             row["Parental_Involvement"], row["Access_to_Resources"],
             row["Motivation_Level"], int(row["Previous_Scores"]),
             int(row["Exam_Score"])),
        )
    conn.commit()

tab1, tab2, tab3 = st.tabs(["Module 1: NumPy and Pandas",
                            "Module 2: Visualization",
                            "Module 3: Database (SQLite)"])

with tab1:
    st.header("Module 1: NumPy and Pandas")

    st.subheader("First 10 student records")
    st.dataframe(raw_df.head(10))

    st.subheader("Dataset information")
    buffer = io.StringIO()
    raw_df.info(buf=buffer)
    st.text(buffer.getvalue())

    st.subheader("Missing values")
    st.write("Missing values before handling:")
    st.write(raw_df.isnull().sum())
    st.write("The missing values are in text columns, so they were filled "
             "with the mode (most frequent value).")
    st.write("Missing values after handling:", int(df.isnull().sum().sum()))

    st.subheader("Statistics using NumPy")
    scores = np.array(df["Exam_Score"])
    hours = np.array(df["Hours_Studied"])
    st.write("Mean of Exam_Score:", round(np.mean(scores), 2))
    st.write("Median of Exam_Score:", np.median(scores))
    st.write("Standard deviation of Exam_Score:", round(np.std(scores), 2))
    st.write("Minimum Hours_Studied:", np.min(hours))
    st.write("Maximum Hours_Studied:", np.max(hours))
    st.write("Students scoring above 80:", np.sum(scores > 80))

    st.subheader("New columns: Study_Efficiency and Performance_Category")
    st.dataframe(df[["Hours_Studied", "Exam_Score", "Study_Efficiency",
                     "Performance_Category"]].head(10))

with tab2:
    st.header("Module 2: Data Exploration and Visualization")

    st.subheader("Filters")
    c1, c2, c3, c4 = st.columns(4)
    gender_list = c1.multiselect("Gender", df["Gender"].unique(),
                                 default=list(df["Gender"].unique()))
    parent_list = c2.multiselect("Parental Involvement",
                                 df["Parental_Involvement"].unique(),
                                 default=list(df["Parental_Involvement"].unique()))
    resource_list = c3.multiselect("Access to Resources",
                                   df["Access_to_Resources"].unique(),
                                   default=list(df["Access_to_Resources"].unique()))
    motivation_list = c4.multiselect("Motivation Level",
                                     df["Motivation_Level"].unique(),
                                     default=list(df["Motivation_Level"].unique()))

    filtered = df[(df["Gender"].isin(gender_list)) &
                  (df["Parental_Involvement"].isin(parent_list)) &
                  (df["Access_to_Resources"].isin(resource_list)) &
                  (df["Motivation_Level"].isin(motivation_list))]

    if len(filtered) == 0:
        st.warning("No data for the selected filters.")
    else:
        st.subheader("Overall statistics")
        m1, m2, m3 = st.columns(3)
        m1.metric("Average Exam Score", round(filtered["Exam_Score"].mean(), 2))
        m2.metric("Average Attendance", round(filtered["Attendance"].mean(), 2))
        m3.metric("Average Study Hours", round(filtered["Hours_Studied"].mean(), 2))

        st.subheader("Visualizations")
        left, right = st.columns(2)

        fig1, ax1 = plt.subplots()
        avg_gender = filtered.groupby("Gender")["Exam_Score"].mean()
        ax1.bar(avg_gender.index, avg_gender.values)
        ax1.set_title("Average Exam Score by Gender")
        ax1.set_xlabel("Gender")
        ax1.set_ylabel("Average Exam Score")
        left.pyplot(fig1)

        fig2, ax2 = plt.subplots()
        counts = filtered["Performance_Category"].value_counts()
        ax2.pie(counts.values, labels=counts.index, autopct="%1.1f%%")
        ax2.set_title("Performance Categories")
        right.pyplot(fig2)

        fig3, ax3 = plt.subplots()
        ax3.hist(filtered["Exam_Score"], bins=15, edgecolor="black")
        ax3.set_title("Distribution of Exam Scores")
        ax3.set_xlabel("Exam Score")
        ax3.set_ylabel("Number of Students")
        left.pyplot(fig3)

        fig4, ax4 = plt.subplots()
        ax4.scatter(filtered["Hours_Studied"], filtered["Exam_Score"])
        ax4.set_title("Study Hours vs Exam Score")
        ax4.set_xlabel("Hours Studied")
        ax4.set_ylabel("Exam Score")
        right.pyplot(fig4)

        st.subheader("Average Exam Score by Parental Involvement")
        summary = filtered.groupby("Parental_Involvement")["Exam_Score"].mean().reset_index()
        summary.columns = ["Parental_Involvement", "Average_Exam_Score"]
        st.dataframe(summary)

        st.subheader("Factors affecting Exam Score")
        corr = filtered.corr(numeric_only=True)["Exam_Score"]
        corr = corr.drop(["Exam_Score", "Study_Efficiency"]).round(2)
        st.write("Correlation of each numeric column with Exam_Score:")
        st.dataframe(corr.sort_values(ascending=False).to_frame("Correlation"))

        st.download_button("Download filtered data as CSV",
                           filtered.to_csv(index=False),
                           file_name="filtered_students.csv",
                           mime="text/csv")

with tab3:
    st.header("Module 3: Database Operations (SQLite)")

    choice = st.selectbox("Select operation",
                          ["Read", "Search", "Create", "Update", "Delete"])

    genders = ["Male", "Female"]
    levels = ["Low", "Medium", "High"]

    if choice == "Read":
        st.subheader("All student records")
        data = pd.read_sql_query("SELECT * FROM student", conn)
        st.write("Total records:", len(data))
        st.dataframe(data)

    elif choice == "Search":
        st.subheader("Search student by Student_ID")
        sid = st.number_input("Enter Student_ID", min_value=1, step=1)
        if st.button("Search"):
            result = pd.read_sql_query("SELECT * FROM student WHERE Student_ID = ?",
                                       conn, params=(int(sid),))
            if len(result) == 0:
                st.error("Student not found")
            else:
                st.dataframe(result)

    elif choice == "Create":
        st.subheader("Add a new student")
        gender = st.selectbox("Gender", genders)
        age = st.number_input("Age", min_value=5, max_value=60, value=18)
        hours = st.number_input("Hours Studied", min_value=0, max_value=100, value=10)
        attendance = st.number_input("Attendance", min_value=0, max_value=100, value=80)
        parental = st.selectbox("Parental Involvement", levels)
        resources = st.selectbox("Access to Resources", levels)
        motivation = st.selectbox("Motivation Level", levels)
        previous = st.number_input("Previous Scores", min_value=0, max_value=100, value=70)
        score = st.number_input("Exam Score", min_value=0, max_value=100, value=70)

        if st.button("Add Student"):
            cur.execute(
                """INSERT INTO student (Gender, Age, Hours_Studied, Attendance,
                   Parental_Involvement, Access_to_Resources, Motivation_Level,
                   Previous_Scores, Exam_Score)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (gender, int(age), int(hours), int(attendance), parental,
                 resources, motivation, int(previous), int(score)))
            conn.commit()
            st.success("Student added with Student_ID " + str(cur.lastrowid))
            st.write("Latest records:")
            st.dataframe(pd.read_sql_query(
                "SELECT * FROM student ORDER BY Student_ID DESC LIMIT 5", conn))

    elif choice == "Update":
        st.subheader("Update student details")
        sid = st.number_input("Enter Student_ID to update", min_value=1, step=1)
        old = pd.read_sql_query("SELECT * FROM student WHERE Student_ID = ?",
                                conn, params=(int(sid),))
        if len(old) == 0:
            st.warning("Student not found")
        else:
            st.write("Current record:")
            st.dataframe(old)
            gender = st.selectbox("New Gender", genders,
                                  index=genders.index(old["Gender"][0]))
            age = st.number_input("New Age", min_value=5, max_value=60, value=18)
            hours = st.number_input("New Hours Studied", min_value=0, max_value=100,
                                    value=int(old["Hours_Studied"][0]))
            attendance = st.number_input("New Attendance", min_value=0, max_value=100,
                                         value=int(old["Attendance"][0]))
            score = st.number_input("New Exam Score", min_value=0, max_value=101,
                                    value=int(old["Exam_Score"][0]))

            if st.button("Update Student"):
                cur.execute(
                    """UPDATE student SET Gender = ?, Age = ?, Hours_Studied = ?,
                       Attendance = ?, Exam_Score = ? WHERE Student_ID = ?""",
                    (gender, int(age), int(hours), int(attendance), int(score), int(sid)))
                conn.commit()
                st.success("Student updated")
                st.write("Updated record:")
                st.dataframe(pd.read_sql_query(
                    "SELECT * FROM student WHERE Student_ID = ?", conn, params=(int(sid),)))

    elif choice == "Delete":
        st.subheader("Delete a student")
        sid = st.number_input("Enter Student_ID to delete", min_value=1, step=1)
        if st.button("Delete Student"):
            cur.execute("SELECT * FROM student WHERE Student_ID = ?", (int(sid),))
            if cur.fetchone() is None:
                st.error("Student not found")
            else:
                cur.execute("DELETE FROM student WHERE Student_ID = ?", (int(sid),))
                conn.commit()
                st.success("Student deleted")
                st.write("Remaining records (last 10):")
                st.dataframe(pd.read_sql_query(
                    "SELECT * FROM student ORDER BY Student_ID DESC LIMIT 10", conn))
