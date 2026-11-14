PY ?= python

.PHONY: setup data test validation-study feature-study train evaluate generate report
setup:
	$(PY) -m pip install -r requirements.txt && $(PY) -m pip install -e .

test:
	$(PY) -m pytest tests -q

validation-study:   ## which validation scheme to select on (DECISIONS.md D1)
	$(PY) -m eventflow.validation_study

feature-study:      ## which feature groups the classical model keeps (DECISIONS.md D8)
	$(PY) -m eventflow.feature_study

# unzip the dataset into data/raw (zip is not tracked by git)
data:
	unzip -j -o AI2210_EventFlow_Dataset.zip -d data/raw

train:      ## usage: make train CONFIG=configs/<name>.yaml
	$(PY) -m eventflow.train --config $(CONFIG)

evaluate:
	$(PY) -m eventflow.evaluate

generate:
	$(PY) -m eventflow.generate

report:
	cd report && latexmk -pdf main.tex
