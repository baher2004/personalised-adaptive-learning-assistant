# How to run the Streamlit app (Part C)

The app is the learner-facing part of the project. You pick a topic, the app gives an explanation from the lecture slides, asks a question, grades your answer, gives feedback, and moves you up or down a level.

**Important:** the app uses an LLM (Qwen2.5-1.5B-Instruct), so it needs a **GPU**. Run it in **Google Colab with a free T4 GPU**, not on a laptop. On a laptop without a GPU the app opens but only shows "No GPU found".

---

## What you need
- A Google account with Colab.
- `NLP_Project6_Main.zip`: the project folder zipped (see the README, "How to run", step 1).
- `notebooks/colab_run_app.ipynb`.

## Steps

**1. Open the app notebook in Colab.** Go to colab.research.google.com, choose **File → Upload notebook**, and pick `colab_run_app.ipynb`.

**2. Choose the GPU.** **Runtime → Change runtime type → T4 GPU → Save.**

![T4 GPU](images/01_v1_runtime_T4.jpg)

**3. Upload the project zip.** Use one of these:
- open the **Files** panel (folder icon on the left) and upload `NLP_Project6_Main.zip`; or
- put `NLP_Project6_Main.zip` in your Google Drive (`MyDrive/`). The notebook then asks for permission to mount Drive.

**4. Run the first code cell (setup).** It unzips the project to `/content/NLP_Project6_Main`, installs `requirements-colab.txt`, and prints the GPU name. You should see `GPU: Tesla T4`. If it says `NONE`, go back to step 2.

![GPU check](images/14_v2_final_run_gpu_check.jpg)

**5. (Optional, about 3 minutes) Run the walkthrough cell.** It clicks through the real app automatically: Explain, Ask, a wrong answer, feedback, re-explanation and one agent turn. It writes `eval/partC/app_walkthrough.md`, and the expected last line is `exceptions during the whole walkthrough: 0`.

![walkthrough](images/08_v1_app_walkthrough_0_exceptions.jpg)

**6. Run the "start the app" cell.** It starts Streamlit on port 8501 with this command:

```
python -m streamlit run app/streamlit_app.py --server.port 8501 --server.headless true \
       --server.enableCORS false --server.enableXsrfProtection false
```

After about 10 seconds it prints the Streamlit log and a **link**. Click the link: the app opens in a new browser tab through **Colab's own private proxy**. Only your signed-in Google account can open it. We do not use public tunnels (ngrok and similar), so the private lecture text is not exposed.

![streamlit started](images/05_v1_streamlit_started_private_proxy.jpg)

**7. Use the app.**
1. Choose a topic and press **Explain this topic**. The first click loads the model, which takes about 1 minute.
2. Press **Ask me a question**, choose an answer and press **Submit answer**.
3. Read the feedback and the next step. Two right answers in a row move you up one level. Two wrong answers move you down one level and trigger a focused re-explanation.
4. The **sidebar** shows the mastery bar per topic, the **Tutor mode** switch (Core loop or Tutor agent, the bonus) and **Reset profile**.

![app home](images/06_v1_app_home.jpg)

![explanation and question](images/07_v1_app_explanation_and_question.jpg)

**8. Stop the app.** In a new cell run `app.terminate()`, or use **Runtime → Disconnect and delete runtime** when you are done.

## If something goes wrong

| Problem | What to do |
|---|---|
| The app tab is blank | Read `/content/streamlit.log`. The CORS / XSRF flags above must be set; the notebook already sets them |
| "No GPU found" in the app | Runtime → Change runtime type → T4 GPU, then run the cells again |
| "Cannot connect to GPU backend" | The free GPU quota is used up for today. Try later or use another authorised account. Do **not** choose "Connect without GPU" |
| "Could not create a valid question, please try again" | Normal sometimes: no candidate passed all checks. Press **Ask me a question** again |
| Out of memory | Do not run the master notebook's evaluations in the same runtime. Start a fresh runtime for the app |

## Run on a laptop (no LLM, tests only)
From the project folder:

```
pip install -r requirements.txt
python -m pytest -q          # 73 fast tests, no GPU needed
```

`streamlit run app/streamlit_app.py` also starts on a laptop, but without a GPU it only shows the "No GPU found" message.

*The screenshots are real ones from our Colab runs on 17–18 Dec 2026.*
