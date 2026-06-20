from learn.dataset import get_data, interval_filter, make_list_data

c=0
raw_data, generated_data = get_data()
for d in raw_data:
    x = interval_filter(d)
    if x != None:
        c+=1
        
print(c)