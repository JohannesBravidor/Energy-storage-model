from matplotlib import pyplot as plt


def plot_dispatch_summary(results, fig_path):
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Plot 1: Cashflow
    axes[0, 0].plot(results['hour'], results['cashflow_eur'], label='Cash Flow (EUR)', color='blue')
    axes[0, 0].set_xlabel('Hour')
    axes[0, 0].set_ylabel('Cashflow (EUR)')
    axes[0, 0].set_title('Cashflow Over Time')
    axes[0, 0].grid()
    axes[0, 0].legend()
    
    # Plot 2: Price
    axes[0, 1].plot(results['hour'], results['price_eur'], label='Price (EUR)', color='green')
    axes[0, 1].set_xlabel('Hour')
    axes[0, 1].set_ylabel('Price (EUR/MWh)')
    axes[0, 1].set_title('Price Over Time')
    axes[0, 1].grid()
    axes[0, 1].legend()
    
    # Plot 3: State of Charge
    axes[1, 0].plot(results['hour'], results['state_of_charge_mwh'], label='SOC (MWh)', color='orange')
    axes[1, 0].set_xlabel('Hour')
    axes[1, 0].set_ylabel('State of Charge (MWh)')
    axes[1, 0].set_title('Battery State of Charge')
    axes[1, 0].grid()
    axes[1, 0].legend()
    
    # Plot 4: Cumulative Cashflow
    axes[1, 1].plot(results['hour'], results['cashflow_eur'].cumsum(), label='Cumulative Cashflow (EUR)', color='red')
    axes[1, 1].set_xlabel('Hour')
    axes[1, 1].set_ylabel('Cumulative Cashflow (EUR)')
    axes[1, 1].set_title('Cumulative Cashflow Over Time')
    axes[1, 1].grid()
    axes[1, 1].legend()
    
    plt.tight_layout()
    plt.savefig(fig_path, dpi=100)
    print(f"Plot saved to {fig_path}")
    plt.close()