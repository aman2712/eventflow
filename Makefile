PY ?= python

.PHONY: setup data test report
setup:              ## install the dependencies and this package (inside your venv)
	$(PY) -m pip install -r requirements.txt && $(PY) -m pip install -e .

data:               ## unzip the dataset (not tracked by git) into data/raw
	unzip -j -o AI2210_EventFlow_Dataset.zip -d data/raw

test:
	$(PY) -m pytest -q

report:             ## redraw the figures from results/ and build report/main.pdf
	$(PY) report/make_figures.py
	cd report && (latexmk -pdf -quiet main.tex || tectonic main.tex)

# ---------------------------------------------------------------------------------------------------
# HPC. Run these on your laptop (they also work on the cluster's login node). Code is edited locally,
# mirrored with rsync, and jobs are submitted over ssh. Needs the university VPN and an ssh host alias.
#
#   make hpc-data                                    one-time upload of data/raw
#   make hpc STUDY=gru_inputs [GPU=1]            sync, then run the study as a job array (one task per run)
#   make hpc RUN="run gru --seed 0" GPU=1        sync, then any one eventflow command as a single job
#   make hpc-status | hpc-logs JOB=<id> | hpc-cancel JOB=<id>
#   make hpc-pull                                    merge the cluster's runs into results/, fetch predictions
#
# After a study's array finishes: make hpc-pull, then `eventflow study <name>` locally. Every
# run is found already done, so this only writes the study's table.
# Extra sbatch options: SBATCH="--time=08:00:00 --mem=64G"
# ---------------------------------------------------------------------------------------------------
HPC ?= mbzu-hpc
HPC_DIR ?= ~/projects/eventflow
SBATCH ?=

ON_HPC := $(shell command -v sbatch >/dev/null 2>&1 && echo 1)
ifeq ($(ON_HPC),1)
REMOTE   = bash -c
REMOTE_T = bash -c
else
REMOTE   = ssh $(HPC)
REMOTE_T = ssh -t $(HPC)
endif

# The code mirror never touches data/, results/, logs/ or .git on the cluster.
CODE_EXCLUDES = --exclude .git --exclude data --exclude results --exclude logs --exclude archive \
	--exclude __pycache__ --exclude .venv --exclude .ipynb_checkpoints --exclude '*.egg-info' \
	--exclude .DS_Store --exclude AI2210_EventFlow_Dataset.zip
# Result folders written on the cluster that are copied back (add or update only, never delete).
PULLED_RESULTS = studies tuning validation_design generation error_analysis predictions

.PHONY: hpc-data hpc-sync hpc hpc-status hpc-logs hpc-cancel hpc-pull

hpc-data:
	$(REMOTE) 'mkdir -p $(HPC_DIR)/data/raw'
	rsync -az --partial data/raw/ $(HPC):$(HPC_DIR)/data/raw/

hpc-sync:
ifeq ($(ON_HPC),1)
	@echo "on the HPC: skipping sync"
else
	rsync -az --delete $(CODE_EXCLUDES) ./ $(HPC):$(HPC_DIR)/
	@# tracked results (including the run log): add or update only, never overwrite a newer cluster copy
	rsync -az --update --exclude oof --exclude "*.lock" results/ $(HPC):$(HPC_DIR)/results/
	@# point the cluster repo's HEAD at this commit, so its runs log the right git_commit
	@sha=$$(git rev-parse HEAD); dirty=$$(git status --porcelain --untracked-files=no | head -1); \
	GIT_SSH_COMMAND="ssh -o BatchMode=yes -o ConnectTimeout=15" git push -q -f $(HPC):$(HPC_DIR) HEAD:refs/heads/laptop-sync \
	  && $(REMOTE) "cd $(HPC_DIR) && git reset -q $$sha" \
	  && echo "HPC git HEAD -> $${sha:0:7}$${dirty:+ (uncommitted changes: runs will log $${sha:0:7} but use your working copy)}" \
	  || echo "warning: could not update the cluster repo's HEAD, so its runs will log an older git_commit"
endif

hpc:
	@test -n "$(STUDY)$(RUN)" || { echo 'usage: make hpc STUDY=<study name> [GPU=1]  or  make hpc RUN="<eventflow command>" [GPU=1]'; exit 1; }
	@$(MAKE) --no-print-directory hpc-sync
	@gpu="$(if $(GPU),--gres=gpu:1)"; \
	if [ -n "$(STUDY)" ]; then \
	  n=$$($(PY) -m eventflow study $(STUDY) --tasks) || exit 1; \
	  array=$$([ "$$n" -gt 1 ] && echo "--array=0-$$((n - 1))"); cmd="study $(STUDY)"; \
	else array=""; cmd="$(RUN)"; fi; \
	$(REMOTE) "cd $(HPC_DIR) && mkdir -p logs && echo submitted job \$$(sbatch --parsable $$array $$gpu $(SBATCH) cluster/job.slurm $$cmd): $$cmd $$array"

hpc-status:
	@$(REMOTE) 'squeue -u $$USER -o "%.12i %.12j %.8T %.10M %.10l %R"'

hpc-logs:
	@test -n "$(JOB)" || { echo "usage: make hpc-logs JOB=<job id>"; exit 1; }
	$(REMOTE_T) 'tail -n 100 -f $(HPC_DIR)/logs/*_$(JOB)_*.out $(HPC_DIR)/logs/*_$(JOB)_*.err'

hpc-cancel:
	@test -n "$(JOB)" || { echo "usage: make hpc-cancel JOB=<job id>"; exit 1; }
	$(REMOTE) 'scancel $(JOB)'

# The cluster's run log lands in logs/ (git-ignored) and is merged into ours, never copied over it.
hpc-pull:
ifeq ($(ON_HPC),1)
	@echo "on the HPC: results are already in $(HPC_DIR)/results"
else
	mkdir -p results/oof logs
	rsync -az $(HPC):$(HPC_DIR)/logs/ ./logs/
	rsync -az $(HPC):$(HPC_DIR)/results/experiments.csv logs/hpc_experiments.csv
	$(PY) cluster/merge_runs.py logs/hpc_experiments.csv results/experiments.csv
	rsync -az $(HPC):$(HPC_DIR)/results/oof/ ./results/oof/ || true
	for d in $(PULLED_RESULTS); do rsync -az --update $(HPC):$(HPC_DIR)/results/$$d/ ./results/$$d/ 2>/dev/null || true; done
endif
