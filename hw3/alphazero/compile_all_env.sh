cd env/go
python3 setup.py build_ext --inplace --force

cd ../gobang
python3 setup.py build_ext --inplace --force

cd ../tictactoe
python3 setup.py build_ext --inplace --force