# Training schedule comparison

512 cases per seed. All models evaluated under cap 56.

## Length 12

|Arm|Step|Joint median %|SD|Wins vs always|Wins vs inference only|
|---|---|---|---|---|---|
|trained_cap56|128|2.64|36.72|0|-|
|randomized_time_only|128|87.79|30.40|8|0|
|delayed56|128|97.85|15.23|9|9|
|soft56|128|100.00|2.52|10|8|
|trained_cap56|256|2.64|36.76|0|-|
|randomized_time_only|256|77.54|29.38|7|0|
|delayed56|256|96.88|17.66|9|9|
|soft56|256|100.00|4.19|10|9|
|trained_cap56|512|2.64|36.72|0|-|
|randomized_time_only|512|77.05|29.79|7|0|
|delayed56|512|95.12|17.59|9|9|
|soft56|512|99.90|4.31|10|9|

## Length 24

|Arm|Step|Joint median %|SD|Wins vs always|Wins vs inference only|
|---|---|---|---|---|---|
|trained_cap56|128|0.29|35.92|0|-|
|randomized_time_only|128|78.81|34.72|7|0|
|delayed56|128|94.04|24.92|9|9|
|soft56|128|86.91|9.28|10|6|
|trained_cap56|256|0.29|35.98|0|-|
|randomized_time_only|256|69.34|32.78|6|0|
|delayed56|256|93.16|27.37|9|9|
|soft56|256|89.26|11.41|10|7|
|trained_cap56|512|0.29|35.90|0|-|
|randomized_time_only|512|66.99|32.29|6|0|
|delayed56|512|92.97|27.76|9|9|
|soft56|512|92.19|11.64|10|7|

## Early accuracy, length 12

|Model|Seed|Correct at 16|Correct at 512|
|---|---|---|---|
|delayed56|42|510|512|
|soft56|42|511|466|
|delayed56|123|506|512|
|soft56|123|492|512|
|delayed56|777|511|512|
|soft56|777|505|512|
|delayed56|1|512|478|
|soft56|1|511|464|
|delayed56|2|508|512|
|soft56|2|509|512|
|delayed56|3|250|369|
|soft56|3|509|512|
|delayed56|5|509|475|
|soft56|5|510|512|
|delayed56|8|510|509|
|soft56|8|511|512|
|delayed56|13|509|512|
|soft56|13|511|474|
|delayed56|21|508|512|
|soft56|21|510|512|
|trained_cap56|42|0|0|
|trained_cap56|123|49|70|
|trained_cap56|777|471|472|
|trained_cap56|1|311|419|
|trained_cap56|2|6|6|
|trained_cap56|3|193|276|
|trained_cap56|5|0|0|
|trained_cap56|8|383|383|
|trained_cap56|13|0|0|
|trained_cap56|21|9|10|
|randomized_time_only|42|511|488|
|randomized_time_only|123|505|507|
|randomized_time_only|777|511|398|
|randomized_time_only|1|512|85|
|randomized_time_only|2|507|510|
|randomized_time_only|3|508|256|
|randomized_time_only|5|507|512|
|randomized_time_only|8|510|471|
|randomized_time_only|13|512|478|
|randomized_time_only|21|506|285|
