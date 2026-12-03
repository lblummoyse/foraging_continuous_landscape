# Settings shared by the figures: fonts, colours, markers and sizes
import matplotlib.pyplot as plt

FONT = 8.5
FONT_LABEL = 9
FONT_TICK = 7.5
FONT_LEGEND = 7.5
FONT_LETTER = 9.5
plt.rcParams.update({'font.size': FONT,'text.usetex': False,'font.family': 'serif','font.serif': ['cmr10'],'mathtext.fontset': 'cm',
'axes.formatter.use_mathtext': True,'axes.unicode_minus': False,'axes.labelsize': FONT_LABEL,'xtick.labelsize': FONT_TICK,'ytick.labelsize': FONT_TICK})

COLORS_TH = ['#0072B2','#E69F00','#009E73']
MARKERS_TH = ['D','s','^']
COLORS_T = ['#D55E00','#56B4E9']
MARKERS_T = ['v','o']
COLOR_STAT = 'k'
MARKER_STAT = 'o'
COLORS_G = ['#D55E00','#56B4E9','#CC79A7']
MARKERS_G = ['v','o','P']
COLOR_GREY = '0.6' # grey of the reference lines
COLOR_LANDSCAPE = '0.8'
LW = 1.3
LW_THIN = 0.9
MS = 3.8
MEW = 0.8
CAPSIZE = 2
LEGEND_LW = 1.5
LEGEND_MS = 4.4
LEGEND_MEW = 0.9
LETTER_X = -0.27
LETTER_Y = 1.04
N_YG = 600
N_BG = 25 # points of the theory curve against b
MARGIN_X = 0.05
MARGIN_Y = 0.03

def panel_letters(axes,x=LETTER_X,y=LETTER_Y):
        for ax,letter in zip(axes,['(a)','(b)','(c)','(d)','(e)']):
                ax.text(x,y,letter,transform=ax.transAxes,fontsize=FONT_LETTER,va='bottom',ha='left')

def legend_handles(colors,markers):
        return [plt.Line2D([],[],color=c,lw=LEGEND_LW,marker=m,ms=LEGEND_MS,mfc='none',mew=LEGEND_MEW) for c,m in zip(colors,markers)]
