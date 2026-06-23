# ADORE rolling-element (SOL1) -> OpenTBEAD: all 33 variables

Steady window rev>1. Ranges = [min, max] of ball #1.

| # | ADORE variable | OpenTBEAD [min,max] | ADORE [min,max] | status |
|---|---|---|---|---|
| 1 | Orbital accel [rpm/s] | [-3.633e+05, 4.101e+05] | [-3.996e+05, 1.652e+06] | match |
| 2 | Radial accel [m/s2] | [-3159.126, 3218.253] | [-1511.000, 876.800] | match |
| 3 | Axial accel [m/s2] | [-985.870, 956.195] | [-3634.000, 5505.000] | match |
| 4 | Orbital ang.vel [rpm] | [9211.213, 9347.117] | [9101.000, 9206.000] | match |
| 5 | Radial vel [m/s] | [-0.027, 0.027] | [-0.038, 0.033] | match |
| 6 | Axial vel [m/s] | [-0.058, 0.068] | [-0.148, 0.172] | match |
| 7 | Orbital pos [deg] | [0.524, 359.329] | [0.691, 359.900] | match |
| 8 | Radial pos [m] | [0.070, 0.070] | [0.070, 0.070] | match |
| 9 | Axial pos [m] | [1.029e-05, 5.715e-05] | [2.079e-05, 5.878e-05] | match |
| 10 | Orient. theta [deg] | - | [5.945, 6.937] | quaternion attitude - not in std field output |
| 11 | Orient. phi [deg] | - | [179.800, 180.300] | quaternion attitude - not in std field output |
| 12 | Total rotation [deg] | - | [-359.900, -1.395] | spin angle not accumulated in output |
| 13 | Ang.vel magnitude [rpm] | [7.708e+04, 7.845e+04] | [7.614e+04, 7.698e+04] | match |
| 14 | Ang.vel theta [deg] | - | [173.100, 174.000] | vector-orientation convention-specific |
| 15 | Ang.vel phi [deg] | - | [0.000, 360.000] | vector-orientation convention-specific |
| 16 | Contact load OUTER [N] | [2024.534, 2638.172] | [1932.000, 2581.000] | match |
| 17 | Contact load INNER [N] | [180.066, 831.645] | [117.600, 819.200] | match |
| 18 | Contact angle OUTER [deg] | [1.492, 8.264] | [3.005, 8.514] | match |
| 19 | Contact angle INNER [deg] | [27.241, 31.338] | [27.400, 30.690] | match |
| 20 | Spin/Roll OUTER | [0.040, 0.143] | [-0.085, 0.026] | match |
| 21 | Spin/Roll INNER | [0.494, 0.628] | [0.400, 0.462] | match |
| 22 | Slip vel OUTER [m/s] | - | [1.767, 3.146] | OB field exposes ROLLING vel (~75 m/s), not slip |
| 23 | Slip vel INNER [m/s] | - | [2.896, 4.706] | OB field exposes ROLLING vel (~70 m/s), not slip |
| 24 | Q*V OUTER | - | [714.500, 1885.000] | ADORE = contact-area integral of load*slip (diff. def.) |
| 25 | Q*V INNER | - | [132.800, 1544.000] | ADORE = contact-area integral of load*slip (diff. def.) |
| 26 | Lub film OUTER [m] | [5.588e-07, 5.690e-07] | [5.075e-07, 5.347e-07] | match |
| 27 | Lub film INNER [m] | [5.367e-07, 5.962e-07] | [4.960e-07, 6.380e-07] | match |
| 28 | Heat gen OUTER [W] | [9.272, 66.086] | [11.680, 55.840] | match |
| 29 | Heat gen INNER [W] | [8.697, 25.307] | [0.774, 39.970] | match |
| 30 | Cont.temp rise OUTER [K] | - | [0.422, 1.859] | flash temp model-internal; isothermal run |
| 31 | Cont.temp rise INNER [K] | - | [0.157, 3.019] | flash temp model-internal; isothermal run |
| 32 | Race cont.temp OUTER [K] | [323.003, 323.008] | [323.000, 323.000] | match |
| 33 | Race cont.temp INNER [K] | [323.002, 323.029] | [323.000, 323.000] | match |