import pandas as pd,json
a=json.load(open('model_input_data.json'))
s=pd.read_csv('m5_subset_weekly.csv')
r=[]
def add(name,sym,val,unit,period,loc,form,level,meaning,problem,rec,sens='是',sku='全局'):
    file,line=loc.split(':')
    r.append([name,sym,val,unit,period,file,line,form,level,meaning,problem,rec,sens,sku])
for i,x in s.groupby('item_id'):
    p=a['sku_params'][i]
    h=x[x.t<=16]
    price=x.sell_price.mean()
    def item(*args):add(*args,sku=i)
    item('sales','S_it','逐周见 m5_subset_weekly.csv demand','件','周','数据.py:25–41','sum(qty in wm_yr_wk)','A','观测销售量','受缺货截尾和残周影响','保留可售及覆盖天数','否')
    item('selling_price','P_it','逐周见 m5_subset_weekly.csv sell_price','USD/件','周','数据.py:43–49','门店×SKU×周关联','A','M5售价','非进价','保留发布时间','否')
    item('average_price','P_i',price,'USD/件','24周','数据.py:75','mean(P_it)','B','算术均价','含测试期','改用截至决策时点可见值')
    item('demand_mean','d_bar',x.d_bar.iloc[0],'件/周','前16周','数据.py:62–69','round(mean(S),2)','B','名义需求','使用历史段内的未来值','逐期截至上期估计')
    item('demand_std','sigma_i','未使用','件/周','前16周','数据.py:61–70','无','U','未进入模型','不能用标准差解释半径','可作诊断','否')
    item('diagnostic_sd','s_i',h.demand.std(),'件/周','前16周','phase0/tests/parameters.py:diagnostic_sd','sample sd(ddof=1)','B','审计附算','非原输入','仅诊断','否')
    item('uncertainty_radius','d_hat',x.d_hat.iloc[0],'件/周','前16周','数据.py:63–70','round(max(max(S)-mean(S),0.25*mean(S)),2)','E','样本上偏差加人为下限','极值敏感','单独校准下限')
    item('sample_upside','u_i',h.demand.max()-h.demand.mean(),'件/周','前16周','数据.py:65','max(S)-mean(S)','B','经验上偏差','样本短','验证稳定性')
    item('purchasing_cost','c_i',p['unit_cost'],'USD/件','静态','数据.py:76','round(0.6*P_i,2)','E','代理进价','无供应商依据','外部配置或采购记录')
    item('gross_margin','P_i-c_i','未建模','USD/件','静态','models.py:108–109','可推算 P_i-c_i','U','单位毛利','无真实进价','取实际成本后计算')
    item('fixed_order_cost','K_i',p['fixed_order_cost'],'USD/SKU订单','下单周','数据.py:79','40','E','开关费用','未合并供应商订单','明确计费主体')
    item('holding_cost','h_i',p['holding_cost'],'USD/(件·周)','周','数据.py:77','round(0.03*c_i,3)','E','期末持有','简单年化高','按年率及周长换算')
    item('backorder_cost','p_i',p['shortage_cost'],'USD/(件·周)','周','数据.py:78','round(1.8*P_i,2)','E','累计欠交惩罚','持续计费','单列服务罚金依据')
    item('lead_time','L_i',p['lead_time'],'周','周','数据.py:81','1+idx%2','E','下单到收货','依字典序','按采购记录配置')
    item('MOQ','m_i',p['moq'],'件/单','下单周','数据.py:80','int(round(0.5*d_bar))','E','最低订购','非合同数据','核实交易条款')
    item('unit_volume','v_i',p['unit_vol'],'抽象体积/件','静态','数据.py:82','1+0.5*(idx%3)','E','单位占用','依字典序','统一物理体积')
    item('initial_inventory','I_i0',x.d_bar.iloc[0],'件','期初','models.py:80','第一周d_bar × 1周','E','初始现货','长提前期缺保护','读取状态或预热')
    item('order_upper','M_i',a['budget_limit']/p['unit_cost'],'件','周','models.py:85–86','budget_limit/c_i','E','开关联动上界','随预算变化','与真实供给上限取小')
for row in [
('store','store','CA_1','门店','静态','数据.py:13','指定','E','研究对象','单店','可配置'),
('sku_count','n',12,'SKU','静态','数据.py:14–23','全validation销量前12','E','范围','未来选择','历史截点筛选'),
('horizon','T',24,'周标签','一次','数据.py:15,36','末24标签','E','优化期','末期2天','完整周'),
('calibration','H',16,'周','一次','数据.py:57','前16期','E','估计窗','覆盖计划开头','分离校准期'),
('scoring','T-H',8,'周标签','一次','experiments.py:56','17–24','E','评分窗','51天','独立测试'),
('radius_floor','rho',0.25,'比例','周','数据.py:65','0.25','E','半径下限','未经验证','验证集校准'),
('budget','A',a['budget_limit'],'USD','每周','数据.py:95–98','round(0.90*sum(c*d_bar),2)','E','仅变动进价','结构性不足','外部预算'),
('capacity','C',a['capacity_limit'],'抽象体积','周末','数据.py:94–97','round(0.85*sum(v*d_bar),2)','E','静态容量','重建为2155.34','显式舍入与物理容量'),
('initial_backlog','B_i0',0,'件','期初','models.py:80','净库存初始化','E','无欠单','无实际状态','按状态输入'),
('pipeline','P_i0',0,'件','期初','models.py:81–82','t-L<1到货为0','E','无期前订单','冷启动','按到期周输入'),
('lost_sales_cost','l_i','未实现','USD/件','事件','experiments.py:39–55','无','U','丢失销售','当前全部结转','按业务模式设置'),
('order_multiple','k_i','未实现','件/批','订单','models.py:70–74','无','U','包装倍数','允许小数','按合同配置'),
('gamma','Gamma','0|0.5|1|2|4|8|12|18|24|288','标准化偏差数','全期','experiments.py:260–262','[0,12*24]内扫描','E','不确定性预算','行饱和','只用验证集选择'),
('budget_multiplier','b','0.9|1|1.2|1.5','倍','每周','experiments.py:17–19,162–190','A*b, Gamma=0/1','E','预算情景','基数已打折','与正常预算区分'),
('stress','z','交替或第19–20期','倍','测试周','experiments.py:25–36','d_bar+2*d_hat 或 d_bar','E','构造压力','可超集合','独立报告'),
('knee_ratio','r',0.5,'比例','扫描','experiments.py:218–238','效率低于此前正峰值一半','E','三场景等权拐点','测试选参','预注册验证规则'),
('terminal_value','V','未设置','USD','期末','models.py:108–119','仅末期常规成本','E','尾部处理','末端偏差','单独设计终值')
]:add(*row)
pd.DataFrame(r,columns='parameter_name mathematical_symbol current_value unit time_unit source_file source_location calculation_formula evidence_level business_interpretation potential_problem recommended_treatment requires_sensitivity_analysis sku'.split()).to_csv('phase0/parameter_registry.csv',index=False,encoding='utf-8-sig')
