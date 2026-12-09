.PHONY: install run run-headless dashboard figures smoke clean

install:
	python3 -m pip install -r requirements.txt

run:
	./run.sh

run-headless:
	SIM_HEADLESS=1 ./run.sh --no-show

dashboard:
	./run_dashboard.sh

figures:
	SIM_HEADLESS=1 python3 example.py --no-show --out figures/simulation_echangeur_unique.png

smoke:
	SIM_SMOKE=1 MPLBACKEND=Agg python3 app.py

clean:
	rm -rf figures __pycache__ .pytest_cache
