PYTHONPATH ?= src
PYTHON ?= python3

.PHONY: test demo bench fault-replay load-summary serve clean

test:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m unittest discover -s tests -p "test_*.py" -v

demo:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m trawler_reefer_align.cli demo

bench:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m trawler_reefer_align.cli bench --items 500

fault-replay:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m trawler_reefer_align.cli fault-replay

load-summary:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m trawler_reefer_align.cli load-summary

serve:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m trawler_reefer_align.cli serve --host 0.0.0.0 --port 8000

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	rm -f *.sqlite* *.db*
