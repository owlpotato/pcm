"""
simplified heat pump model

Equations:
    Q_water = m_water * c_water * (Tw2 - Tw1)     
    Q_evap  = m_air   * c_air   * (Ta1 - Ta2)     
    COP     = eta_carnot * T_cond / (T_cond - T_evap)      (temperatures in K)
    Q_cond  = Q_evap * COP / (COP - 1)            
    P_el    = Q_cond / COP

Units: kW, kg/s, degC.
"""
from dataclasses import dataclass
import pandas as pd
import matplotlib.pyplot as plt

C_WATER = 4.186   # kJ/(kg K)
C_AIR = 1.006     # kJ/(kg K)


@dataclass
class HeatPump:
    # ---- change these to simulate a different heat pump ----------------
    q_max: float = 4.95         # max heat output                       [kW]
    eta_carnot: float = 0.50   # share of the ideal Carnot COP reached  [-]
    pinch_evap: float = 5.0    # refrigerant is this much colder than Ta2 [K]
    pinch_cond: float = 5.0    # refrigerant is this much hotter than Tw2 [K]

    def run(self, Ta1, Ta2, Tw1, Tw2=60, m_air=0.732, m_water=0.219, power_from_PV=0.0): #data from datasheet: vwl 75/6 a 230v s2
        """
        Ta1, Ta2 : air temperature in / out of the evaporator   [degC]
        Tw1, Tw2 : water temperature in / out of the condenser  [degC]
        m_air    : air mass flow                                [kg/s]
        m_water  : water mass flow                              [kg/s]
        power_from_PV : electric power available from PV        [kW]
        """
        # 1) heat the water loop takes
        Q_water = m_water * C_WATER * (Tw2 - Tw1)

        # 2) COP from the refrigerant temperatures [K]
        T_evap = Ta2 - self.pinch_evap + 273.15
        T_cond = Tw2 + self.pinch_cond + 273.15
        cop = self.eta_carnot * T_cond / (T_cond - T_evap)

        # 3) most heat the air side can supply as Q_cond
        Q_evap_air = m_air * C_AIR * (Ta1 - Ta2)
        Q_air_limit = Q_evap_air * cop / (cop - 1)

        # 4) result: smallest limit wins
        limits = {"water": Q_water, "air": Q_air_limit, "size": self.q_max}
        limiting_factor = min(limits, key=limits.get)
        Q_cond = limits[limiting_factor]

        # 5) electricity and heat from air at this Q_cond
        P_el = Q_cond / cop
        Q_evap = Q_cond - P_el
            
        return {
            "Q_cond": Q_cond,                 # heat delivered to water   [kW]
            "limiting_factor": limiting_factor,
            "COP": cop,
            "P_el": P_el,                     # electric power            [kW]
            "Q_evap": Q_evap,                 # heat taken from air       [kW]
        }

    def run_timeseries(self, csv_file, dT_air=3.0, Tw1=30.0, Tw2=60):
        """
        Run the heat pump for every row (time step) of the weather csv.

        csv_file : csv with the columns 'timestamp_local' and 'temp_air' [degC]
        dT_air   : air cooling across the evaporator, Ta2 = Ta1 - dT_air [K]
        Tw1, Tw2 : water in / out temperature (constant here)            [degC]
        """
        data = pd.read_csv(csv_file)

        results = []
        for Ta1 in data["temp_air"]:               # one heat pump run per hour
            Ta2 = Ta1 - dT_air
            results.append(self.run(Ta1, Ta2, Tw1, Tw2))

        # put time + outside temperature and the heat pump results in one table
        return pd.concat([data[["timestamp_local", "temp_air"]],
                          pd.DataFrame(results)], axis=1)

    def plot_timeseries(self, df, filename="heat_pump_year.png"):
        """
        Plot Q_cond and P_el over the year.

        df : table returned by run_timeseries
        """
        time = pd.to_datetime(df["timestamp_local"], utc=True)

        fig, ax = plt.subplots(figsize=(11, 4.5))
        ax.plot(time, df["Q_cond"], label="Q_cond (heat delivered)", linewidth=0.8)
        ax.plot(time, df["P_el"], label="P_el (electric power)", linewidth=0.8)
        ax.set_xlabel("Time")
        ax.set_ylabel("Power [kW]")
        ax.set_title("Heat pump over the year")
        ax.grid(alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(filename, dpi=130)
        plt.show()


if __name__ == "__main__":
    CSV_FILE = "karlsruhe_merged_hourly.csv"

    hp = HeatPump()
    df = hp.run_timeseries(CSV_FILE, dT_air=3.0, Tw1=30.0, Tw2=60)

    df.to_csv("heat_pump_results.csv", index=False)
    hp.plot_timeseries(df)
    print(df.head())

    # hourly time steps: kW * 1 h = kWh
    print(f"\nHeat delivered:  {df['Q_cond'].sum():.0f} kWh")
    print(f"Electricity:     {df['P_el'].sum():.0f} kWh")
    print(f"Average COP:     {df['Q_cond'].sum() / df['P_el'].sum():.2f}")
    print("\nHours limited by:")
    print(df["limiting_factor"].value_counts())
