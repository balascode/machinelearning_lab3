# Machine Learning — Lab 3, Block 1

This is our group repository for the third Machine Learning lab (732A99/TDDE01/732A68) at Linköping University. As in the previous labs, each of us will complete one practical assignment and one theory question. We will put everything together in one PDF for submission on LISAM.

## Who is doing what?

| Member | Practical assignment | Theory question | Source file |
| --- | --- | --- | --- |
| Balaji | 2 — Kernel methods | 1 — Kernel trick | `Balaji/assignment2.R` |
| Hampus | 3 — Support vector machines | 2 — Hyperparameter C | `Hampus/assignment3.R` |
| Thai | 4 — Neural networks | 3 — Mini-batch and epoch | `Thai/assignment4.R` |

Balaji has chosen Assignment 2. The other two assignments are proposed; Hampus and Thai can confirm or swap them before starting. If we swap, update the paths in `report.Rmd`, this README and the theory assignments accordingly.

Assignment 1 is theory this time. The three practical assignments are numbered 2, 3 and 4.

## Folder structure

```text
machinelearning_lab3/
├── Balaji/
│   ├── assignment2.R
│   └── assignment2.Rmd
├── Hampus/
│   ├── assignment3.R
│   └── assignment3.Rmd
├── Thai/
│   ├── assignment4.R
│   └── assignment4.Rmd
├── data/
│   ├── stations.csv
│   └── temps50k.csv
├── resources/
│   ├── Lab3Block1_2026.pdf
│   └── Lab3Block1_2021_SVMs_St.R
├── assignment1.Rmd
├── report.Rmd
├── machinelearning_lab3.Rproj
├── README.md
└── .gitignore
```

`report.pdf` is generated locally when we render the report. It is not tracked by Git, so we avoid conflicts between different versions of the PDF.

The `.R` files are where we write our analysis and report explanations. The corresponding `.Rmd` files are generated from them using `knitr::spin()`. The theory answers go directly into `assignment1.Rmd`. The main report, `report.Rmd`, includes all four assignments and builds the code appendix automatically.

Keep the original datasets and the professor's starter script unchanged. Use the `resources` folder for reference materials. Keep this repository private and only upload course materials or datasets if sharing them with our group through GitHub is permitted. Otherwise, each member should copy the original files from the course page into the same local folders.

## What the lab requires

The 2026 lab instructions say that the instructions and submission procedure from the previous labs still apply. Use the specified partitioning code from Lecture 1a, slide 34, unless an assignment provides its own procedure. Use `set.seed(12345)` before functions involving randomness unless the lab states otherwise. The supplied Lab 3 templates explicitly use `set.seed(1234567890)`; preserve the provided seed and splitting procedure where applicable and set seeds for any additional random operations as required.

The report should be concise (typically 2–4 pages of text plus the necessary figures and the code appendix). Include the actual results, the required plots, and the complete code. Submit one combined PDF through LISAM before the course deadline. Do not include unnecessary console printouts or progress messages.

### Assignment 1 — Theory

Write the answers in `assignment1.Rmd`, under the corresponding question headings:

1. What is the kernel trick?
2. In SVM formulations that use a hyperparameter C, what is the purpose of C?
3. In neural networks, what do we mean by mini-batch and epoch?

Use the main course book (MLFC). Each answer must be no more than five sentences and include the relevant page numbers. Check the pages against the actual course edition. Replace the placeholder for your question and coordinate changes to this shared file.

### Assignment 2 — Kernel methods (Balaji)

Files: `data/stations.csv` and `data/temps50k.csv`.

The goal is to forecast temperatures for a selected date and location in Sweden using weather observations from SMHI. Merge the datasets by `station_number`, select a suitable location and date, and build three Gaussian kernels based on geographical distance, date difference and time-of-day difference.

- Use `geosphere::distHaversine()` for geographical distance. Base R and the `geosphere` package are sufficient; no other external package is allowed for the analysis.
- Choose the three kernel widths manually. Do not use cross-validation. Show how the kernel values decrease with distance using plots.
- Predict at 04:00, 06:00, ..., 22:00 and 24:00 (11 times in total). Exclude measurements later than the date and hour being predicted; handle midnight consistently.
- Compute the forecasts once with the sum of the three kernels and again with their product. Plot and compare the results, explaining why the forecasts may differ.

Report the chosen location, date, widths and units so the results can be reproduced. Use base R for the plots and other calculations.

### Assignment 3 — Support vector machines (Hampus, proposed)

Starter file: `resources/Lab3Block1_2021_SVMs_St.R`. The `spam` dataset is included in `kernlab`, so no separate CSV is needed.

Run the supplied SVM code using `kernlab::ksvm()` and the given RBF kernel parameter `sigma = 0.05`. Keep the provided seed, data split, and model-selection procedure. Use the four filters and error estimates to answer the first two questions: which filter should be delivered to the user, and which error estimate is appropriate, with reasons for both choices.

For the third question, complete the manual implementation of the decision function for `filter3`. Use the support vector indices, coefficients and negative intercept obtained from `alphaindex()`, `coef()` and `b()`. Compare the first ten manual decision values with `predict(..., type = "decision")`.

Copy the relevant starter code into your own assignment file and complete it there. Do not source the unchanged starter file, since it contains incomplete code.

### Assignment 4 — Neural networks (Thai, proposed)

Use the `neuralnet` package. Generate the data in R as described in the instructions; there is no separate dataset to download.

1. Generate 500 uniform inputs in [0, 10] and compute their sine values. Use 25 points for training and 475 for testing, with one hidden layer of 10 units and the default logistic activation. Follow the template's random weight initialization in [-1, 1]. Plot and discuss the results; early stopping is not required for this question.
2. Repeat the experiment with linear, ReLU and softplus activation functions. Plot and compare the results.
3. Generate 500 new inputs in [0, 50] and evaluate the network from Question 1 on these inputs. Plot and discuss its predictions.
4. Explain why the predictions approach a constant outside the original training range, using the trained network's weights if needed.
5. Generate 500 inputs in [0, 10], train a network to predict x from sin(x), and predict on the training data. Plot and explain the results. If convergence is a problem, the lab suggests `threshold = 0.1`.

## Getting started

We will use R for the analysis, R Markdown for the report and Git for collaboration. Write report explanations in clear English. There is no need to use Python or another programming language for this lab.

### 1. Clone the repository

Accept the GitHub invitation and copy the HTTPS URL from the repository's **Code** button. In RStudio, go to **File → New Project → Version Control → Git** and paste the URL. Open the cloned project. If you already cloned through Git Bash or GitHub Desktop, just open `machinelearning_lab3.Rproj` in that folder; do not clone it again.

Open the `.Rproj` file whenever you work on the lab. Run `getwd()` in the R Console to check that you are in the project root (the folder containing `report.Rmd`). Use relative paths such as `data/stations.csv`, not absolute paths from your own computer.

### 2. Install the packages

Run this once in the RStudio Console, not inside an assignment file:

```r
install.packages(c("geosphere", "kernlab", "neuralnet",
                   "knitr", "rmarkdown", "callr"))
```

The first three are the analysis packages. The last three are for generating and combining the report, not for solving the kernel assignment. Use only the analysis packages allowed for your assignment. If you already have the packages, there is no need to reinstall them.

If PDF rendering is not already set up from Lab 2, install TinyTeX:

```r
install.packages("tinytex")
tinytex::install_tinytex()
```

Avoid `install.packages()` and `setwd()` in the submitted analysis. Load the required package in the assignment or use `package::function()` so it can run on another computer.

## Writing and testing your assignment

### 1. Pull the latest changes

Before starting work, run `git status` and `git pull origin main` in the Terminal, or use the Git tab in RStudio. Commit or stash unfinished changes before pulling if Git asks you to. Do not overwrite another member's changes.

### 2. Write the analysis and explanation together

Open your own `.R` file. The starter files already contain headings and TODO placeholders. Replace those as you finish each question. Ordinary R comments (`#`) explain the code; Roxygen-style comments (`#'`) become report text. A `#+` line sets the options for the following code chunk.

For example, the following demonstrates the format only (not a solution):

```r
#' # Assignment 2. Kernel methods
#'
#' ## Forecast setup
#'
#' Describe the chosen location and date here.

#+ a2_setup, include=FALSE
stations <- read.csv("data/stations.csv", fileEncoding = "latin1")
temps <- read.csv("data/temps50k.csv")

# Add the actual analysis below.

#' ## Results
#'
#' Explain the results after running the code.

#+ a2_example_plot, echo=FALSE, fig.width=6.4, fig.height=4
# Replace this example with the required result plot.
plot(1:5, type = "o", xlab = "Index", ylab = "Example")
```

`include=FALSE` runs a chunk but hides its code and output from the main report. `echo=FALSE` hides the code while allowing plots and results to appear. Use the latter for required figures and tables. Do not use `purl=FALSE`, since the appendix must contain all the code used for the assignments.

Use unique chunk names with an assignment prefix (`a2_`, `a3_`, `a4_`). Do not change global knitting options in an individual assignment. Keep the report title and YAML header only in `report.Rmd`, not in the child documents. Each assignment should load its own data and create its own objects, without depending on another member's workspace.

Run the code in RStudio and check the actual output before writing conclusions. Avoid hard-coded paths, unnecessary printouts and manually numbered figure references that might change when we combine the report.

### 3. Convert the R file into R Markdown

Save your `.R` file first. Run only the command for your assignment in the RStudio Console:

```r
# Balaji
knitr::spin("Balaji/assignment2.R", knit = FALSE)

# Hampus
knitr::spin("Hampus/assignment3.R", knit = FALSE)

# Thai
knitr::spin("Thai/assignment4.R", knit = FALSE)
```

`spin()` creates or updates the matching `.Rmd` file. It does not generate the combined PDF. Make changes to the `.R` source and run `spin()` again, rather than editing the generated `.Rmd` alone. Otherwise, the next conversion may overwrite those edits.

If someone prefers to work directly in R Markdown, that is fine. Agree on it first, keep the same `.Rmd` filename, and do not run `spin()` on their manually maintained file. No separate `.R` file is required in that case, since the appendix is extracted from the `.Rmd` file. Keep only one authoritative source for each assignment.

### 4. Test the report

In the project root, run:

```r
rmarkdown::render(
  "report.Rmd",
  knit_root_dir = normalizePath("."),
  params = list(draft = TRUE)
)
```

The draft can be rendered while we work. Unfinished sections are marked with TODOs instead of being silently omitted. The report includes theory first, followed by kernel methods, SVMs, neural networks and the code appendix.

Each assignment is knitted with `quiet = TRUE` to avoid the progress messages that appeared in our Lab 2 PDF. The project root is used for data paths. Each assignment gets a separate evaluation environment, so one member's variables do not overwrite another member's variables. The appendix is extracted using `knitr::purl()` in a separate R session.

If rendering fails, first check the file and chunk named in the error. Make sure required packages are installed and data paths exist. To see the underlying error, run:

```r
tryCatch(
  rmarkdown::render("report.Rmd", knit_root_dir = normalizePath("."),
                    params = list(draft = TRUE), quiet = FALSE),
  error = function(e) message("Render error: ", conditionMessage(e))
)
```

Share the exact error with the group. Do not hide a failed calculation or leave `quiet = FALSE` inside a child inclusion chunk in the final report.

### 5. Commit and push your work

Check your changes with `git status`. Stage only the files you have edited. For example, Balaji can run:

```bash
git add Balaji/assignment2.R Balaji/assignment2.Rmd
git commit -m "Complete kernel methods forecast"
git pull --rebase origin main
git push origin main
```

Hampus and Thai should use their own file paths and commit messages. Include `assignment1.Rmd` in a commit when you finish your theory answer. If Git reports a conflict, coordinate with the other member before resolving it; do not force-push. Check `git status` again after pushing.

We will continue working on `main`, as in the previous labs. Coordinate edits to `README.md`, `report.Rmd` and `assignment1.Rmd`. Generated PDFs, RStudio session files and knitting output directories should not be committed.

## Combining the final report

Once everyone has finished, one person should pull the latest files, check that the `.Rmd` files match their sources and restart R (Session → Restart R in RStudio). Do not regenerate a directly maintained `.Rmd` from a stale `.R` file.

Run this from the project root:

```r
rmarkdown::render(
  "report.Rmd",
  knit_root_dir = normalizePath("."),
  params = list(draft = FALSE)
)
```

Final mode stops if any assignment file is missing or still contains a `TODO:` placeholder. It does not replace a manual review of the report. Open `report.pdf` and check every section. Only the coordinator needs to produce the final submission copy. If we decide to archive the final PDF in Git, agree on that first rather than tracking each draft.

## Before submission

- [ ] All three theory questions are answered from MLFC, with verified page references and no more than five sentences each.
- [ ] All practical questions have been answered and the required plots are visible.
- [ ] Package restrictions, data partitioning, random seeds and other instructions have been followed.
- [ ] No future weather observations are used in the forecasts.
- [ ] The interpretations agree with the actual results and do not make unsupported claims.
- [ ] The PDF has correct student names and no TODOs, knitting messages, broken references or unnecessary output.
- [ ] The appendix contains the complete code used to produce the results.
- [ ] The report renders from a clean R session, and all members understand their work.
- [ ] The final PDF has been submitted through LISAM before the deadline.

If a file path or a task changes, update the relevant source and tell the rest of the group before pushing. We only need one final report, not three separate submissions.
