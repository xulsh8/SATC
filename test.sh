python SATC_demo.py --data_name "LEVIR-CD_256" \
                    --img1_path "./sample/T1/1.png" \
                    --img2_path "./sample/T2/1.png"

python eval_SATC.py --data_name "SECOND" \
                    --type_name "building" \
                    --data_path "/home/SECOND/test" \
                    --list_path "/home/SECOND/test.txt"
