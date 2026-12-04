# One-shot build for the AAAI-27 submission:
#   make            -> build the three PDFs, clean LaTeX intermediates,
#                      and pack code_supplement.zip (code only, no paper dir)
#   make paper/supp/checklist  -> build a single PDF
#   make zip        -> rebuild only the code archive
#   make distclean  -> also remove the PDFs and the archive

PAPER_DIR := AuthorKit27
DOCS      := TraceStructureCameraReady SupplementaryDocument ReproducibilityChecklist
LATEXMK   := latexmk -pdf -cd -interaction=nonstopmode -halt-on-error
ZIP       := code_supplement.zip

.PHONY: all pdfs paper supp checklist clean zip distclean

all:
	$(MAKE) pdfs
	$(MAKE) clean
	$(MAKE) zip

pdfs:
	$(LATEXMK) $(addprefix $(PAPER_DIR)/,$(DOCS))

paper:
	$(LATEXMK) $(PAPER_DIR)/TraceStructureCameraReady

supp:
	$(LATEXMK) $(PAPER_DIR)/SupplementaryDocument

checklist:
	$(LATEXMK) $(PAPER_DIR)/ReproducibilityChecklist

# Remove aux/log/bbl etc., keep the PDFs
clean:
	latexmk -c -cd $(addprefix $(PAPER_DIR)/,$(DOCS))

# Code & Data Supplement archive for the conference submission form.
# File list comes from git (tracked + untracked-unignored), so .gitignore
# rules apply: secrets (openai-key), experiment_outputs/, .venv/ and build
# artifacts stay out, and .git metadata is never touched. On top of that,
# exclude the paper directory, all dotfiles, and this Makefile.
# Files are copied to a staging dir where identity strings ($(ANON)) are
# rewritten to [anonymized] before zipping; the working tree is untouched.
STAGE := .code_supplement_stage
ANON  := Ki-Seki

zip:
	rm -rf $(STAGE) $(ZIP)
	mkdir -p $(STAGE)
	git ls-files --cached --others --exclude-standard \
		| grep -vE '^(\.|$(PAPER_DIR)/|Makefile$$)' \
		| while read -r f; do if [ -f "$$f" ]; then cp --parents "$$f" $(STAGE)/; fi; done
	grep -rlI '$(ANON)' $(STAGE) | xargs -r sed -i 's/$(ANON)/[anonymized]/g'
	@if grep -rq '$(ANON)' $(STAGE); then \
		echo 'ERROR: "$(ANON)" survives in binary file(s), cannot anonymize:'; \
		grep -rl '$(ANON)' $(STAGE); rm -rf $(STAGE); exit 1; fi
	cd $(STAGE) && zip -q -X ../$(ZIP) -r .
	rm -rf $(STAGE)
	@unzip -l $(ZIP) | tail -1

distclean: clean
	rm -f $(ZIP) $(addprefix $(PAPER_DIR)/,$(addsuffix .pdf,$(DOCS)))
