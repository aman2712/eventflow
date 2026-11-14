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

# ---------------------------------------------------------------------------
# HPC: run these on your laptop (they also work on the HPC login node itself).
# Code is edited locally, synced with rsync, and jobs are submitted over ssh.
# Needs the VPN and the ssh host alias below.
#   make hpc-data                           one-time upload of data/raw
#   make hpc-sync                           push code (and tracked results) to the HPC
#   make hpc-gpu-check                      sync + submit the GPU smoke test
#   make hpc-train CONFIG=configs/x.yaml    sync + submit a training run (python -m eventflow.train)
#   make hpc-status                         your queued/running jobs
#   make hpc-logs JOB=123456                follow a job's log (Ctrl+C stops following, not the job)
#   make hpc-cancel JOB=123456              cancel a job
#   make hpc-pull                           merge HPC runs into results/experiments.csv, fetch oof + logs
# Extra sbatch options: make hpc-train CONFIG=... SBATCH_ARGS="--time=08:00:00 --mem=64G"
# ---------------------------------------------------------------------------
HPC ?= mbzu-hpc
HPC_DIR ?= ~/projects/eventflow
SBATCH_ARGS ?=

ON_HPC := $(shell command -v sbatch >/dev/null 2>&1 && echo 1)
ifeq ($(ON_HPC),1)
REMOTE   = bash -c
REMOTE_T = bash -c
else
REMOTE   = ssh $(HPC)
REMOTE_T = ssh -t $(HPC)
endif

# Code sync mirrors the laptop (--delete), but never touches data/, results/, logs/ or .git there.
CODE_EXCLUDES = --exclude .git --exclude data --exclude results --exclude logs --exclude outputs \
	--exclude __pycache__ --exclude .venv --exclude .ipynb_checkpoints --exclude '*.egg-info' \
	--exclude .DS_Store --exclude AI2210_EventFlow_Dataset.zip

.PHONY: hpc-data hpc-sync hpc-gpu-check hpc-train hpc-seeds hpc-followup hpc-stage3 hpc-status hpc-logs hpc-cancel hpc-pull

hpc-data:
	$(REMOTE) 'mkdir -p $(HPC_DIR)/data/raw'
	rsync -az --partial data/raw/ $(HPC):$(HPC_DIR)/data/raw/

hpc-sync:
ifeq ($(ON_HPC),1)
	@echo "on the HPC: skipping sync"
else
	rsync -az --delete $(CODE_EXCLUDES) ./ $(HPC):$(HPC_DIR)/
	@# tracked results (incl. experiments.csv): add/update only, never overwrite a newer HPC copy
	rsync -az --update --exclude oof --exclude "*.lock" results/ $(HPC):$(HPC_DIR)/results/
	@# point the HPC repo's HEAD at this commit so runs log the right git_commit (files stay as synced)
	@# (the commit is pushed over ssh straight from this laptop: no GitHub login needed on the HPC)
	@sha=$$(git rev-parse HEAD); dirty=$$(git status --porcelain --untracked-files=no | head -1); \
	GIT_SSH_COMMAND="ssh -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=3" git push -q -f $(HPC):$(HPC_DIR) HEAD:refs/heads/laptop-sync \
	  && $(REMOTE) "cd $(HPC_DIR) && git reset -q $$sha" \
	  && echo "HPC git HEAD -> $${sha:0:7}$${dirty:+ (you have uncommitted changes: runs will log $${sha:0:7} but use your working copy)}" \
	  || echo "warning: could not update the HPC repo's HEAD, so HPC runs will log an older git_commit"
endif

hpc-gpu-check: hpc-sync
	@$(REMOTE) 'cd $(HPC_DIR) && mkdir -p logs && echo "Submitted job $$(sbatch --parsable $(SBATCH_ARGS) cluster/gpu_check.slurm)"'

hpc-train:
	@test -n "$(CONFIG)" || { echo "usage: make hpc-train CONFIG=configs/<name>.yaml"; exit 1; }
	@test -f "$(CONFIG)" || { echo "config not found locally: $(CONFIG)"; exit 1; }
	@$(MAKE) --no-print-directory hpc-sync
	@$(REMOTE) 'cd $(HPC_DIR) && mkdir -p logs && echo "Submitted job $$(sbatch --parsable $(SBATCH_ARGS) cluster/train.slurm $(CONFIG))"'

hpc-seeds:   ## make hpc-seeds CONFIG=configs/x.yaml SEEDS="0 1 2"
	@test -f "$(CONFIG)" || { echo "usage: make hpc-seeds CONFIG=configs/<name>.yaml SEEDS=\"0 1 2\""; exit 1; }
	@$(MAKE) --no-print-directory hpc-sync
	@$(REMOTE) 'cd $(HPC_DIR) && mkdir -p logs && echo "Submitted job $$(sbatch --parsable $(SBATCH_ARGS) cluster/train_seeds.slurm $(CONFIG) $(or $(SEEDS),0))"'

hpc-followup:   ## Stage 3 feature follow-up study (CPU job)
	@$(MAKE) --no-print-directory hpc-sync
	@$(REMOTE) 'cd $(HPC_DIR) && mkdir -p logs && echo "Submitted job $$(sbatch --parsable $(SBATCH_ARGS) cluster/feature_followup.slurm)"'

# All Stage 3 experiments: 4 GRU cleaning configs x 3 seeds, calibrated 3-gram, feature follow-up.
STAGE3_GRU = gru_base gru_burn_in_none gru_burn_in_60 gru_no_spike_handling
hpc-stage3:
	@$(MAKE) --no-print-directory hpc-sync
	@$(REMOTE) 'cd $(HPC_DIR) && mkdir -p logs && \
	  for c in $(STAGE3_GRU); do echo "$$c: job $$(sbatch --parsable --job-name=$$c cluster/train_seeds.slurm configs/stage3/$$c.yaml 0 1 2)"; done; \
	  echo "ngram3_calibrated: job $$(sbatch --parsable --job-name=ngram3_T cluster/train.slurm configs/stage3/ngram3_calibrated.yaml)"; \
	  echo "feature_followup: job $$(sbatch --parsable cluster/feature_followup.slurm)"'

hpc-status:
	@$(REMOTE) 'squeue -u $$USER -o "%.10i %.12j %.8T %.10M %.10l %R"'

hpc-logs:
	@test -n "$(JOB)" || { echo "usage: make hpc-logs JOB=<job id>"; exit 1; }
	$(REMOTE_T) 'tail -n 100 -f $(HPC_DIR)/logs/*_$(JOB).out $(HPC_DIR)/logs/*_$(JOB).err'

hpc-cancel:
	@test -n "$(JOB)" || { echo "usage: make hpc-cancel JOB=<job id>"; exit 1; }
	$(REMOTE) 'scancel $(JOB)'

# The HPC copy of the run log lands in logs/ (git-ignored) and is merged, never copied over.
hpc-pull:
ifeq ($(ON_HPC),1)
	@echo "on the HPC: results are already in $(HPC_DIR)/results"
else
	mkdir -p results/oof logs
	rsync -az $(HPC):$(HPC_DIR)/logs/ ./logs/
	rsync -az $(HPC):$(HPC_DIR)/results/experiments.csv logs/hpc_experiments.csv
	$(PY) cluster/merge_runs.py logs/hpc_experiments.csv results/experiments.csv
	rsync -az $(HPC):$(HPC_DIR)/results/oof/ ./results/oof/ || true
endif
